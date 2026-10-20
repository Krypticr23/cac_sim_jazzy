#!/usr/bin/env python3
"""
Detect ArUco markers in the rover's single RGB camera and publish their poses.

Subscribes the raw image and camera_info, runs the OpenCV ArUco detector, and
solves each tag's pose with solvePnP against the known marker side length.
Poses come out in the image's own frame, which for this rover is
camera_optical_frame (z forward, x right), because that is the frame the
intrinsics describe.

    /aruco/markers       aruco_msgs/MarkerArray, one entry per tag seen
    /aruco/debug_image   the image with detections drawn, when debug_image:=true
    TF                   camera_optical_frame -> aruco_<id>, when publish_tf:=true

Two things to keep honest, both of which silently corrupt every range you get
out of this node rather than failing loudly:

  * marker_length is the side of the BLACK area, not of the printed plate. The
    plate in cac_arena.sdf is 0.40 m because of the quiet zone, the black is
    0.30 m. Pass the black. Getting it wrong scales every translation by the
    ratio and leaves the picture looking perfect.
  * The intrinsics must be the real ones. Gazebo publishes a default
    320x240 camera_info for an rgbd_camera unless the sensor carries an explicit
    <lens><intrinsics> block; urdf/rover.urdf.xacro has that block, and this
    node refuses to run on an all-zero K rather than quietly inventing depth.
"""

import cv2
import numpy as np
import rclpy
from aruco_msgs.msg import Marker, MarkerArray
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import TransformBroadcaster

# OpenCV renamed most of the aruco API in 4.7. Ubuntu 24.04 ships 4.6.0, which
# is still the old API, so bind the calls once here instead of scattering
# hasattr checks through the callback.
_NEW_API = hasattr(cv2.aruco, "ArucoDetector")


def _make_detector(dictionary_name):
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    if _NEW_API:
        params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(dictionary, params)
        return lambda img: detector.detectMarkers(img)
    params = cv2.aruco.DetectorParameters_create()
    return lambda img: cv2.aruco.detectMarkers(img, dictionary, parameters=params)


def _rvec_to_quaternion(rvec):
    """Rodrigues vector -> (x, y, z, w), via the rotation matrix."""
    rot, _ = cv2.Rodrigues(rvec)
    trace = rot.trace()
    if trace > 0.0:
        s = 0.5 / np.sqrt(trace + 1.0)
        return ((rot[2, 1] - rot[1, 2]) * s,
                (rot[0, 2] - rot[2, 0]) * s,
                (rot[1, 0] - rot[0, 1]) * s,
                0.25 / s)
    i = int(np.argmax(np.diag(rot)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2.0 * np.sqrt(1.0 + rot[i, i] - rot[j, j] - rot[k, k])
    q = [0.0, 0.0, 0.0]
    q[i] = 0.25 * s
    q[j] = (rot[j, i] + rot[i, j]) / s
    q[k] = (rot[k, i] + rot[i, k]) / s
    w = (rot[k, j] - rot[j, k]) / s
    return (q[0], q[1], q[2], w)


class ArucoDetectorNode(Node):

    def __init__(self):
        super().__init__('aruco_detector')

        self.declare_parameter('image_topic', '/rgbd/image')
        self.declare_parameter('camera_info_topic', '/rgbd/camera_info')
        self.declare_parameter('dictionary', 'DICT_4X4_50')
        self.declare_parameter('marker_length', 0.30)
        self.declare_parameter('debug_image', True)
        self.declare_parameter('publish_tf', True)

        self.marker_length = float(self.get_parameter('marker_length').value)
        self.publish_tf = bool(self.get_parameter('publish_tf').value)
        self.want_debug = bool(self.get_parameter('debug_image').value)
        dictionary_name = self.get_parameter('dictionary').value

        self.detect = _make_detector(dictionary_name)
        self.bridge = CvBridge()
        self.camera_matrix = None
        self.dist_coeffs = None
        self.warned_no_info = False

        # Corner model in the marker's own frame, x right / y up / z out of the
        # face, in the order detectMarkers returns: TL, TR, BR, BL.
        half = self.marker_length / 2.0
        self.object_points = np.array([[-half,  half, 0.0],
                                       [ half,  half, 0.0],
                                       [ half, -half, 0.0],
                                       [-half, -half, 0.0]], dtype=np.float64)

        self.markers_pub = self.create_publisher(MarkerArray, '/aruco/markers', 10)
        self.debug_pub = (self.create_publisher(Image, '/aruco/debug_image', 1)
                          if self.want_debug else None)
        self.tf_broadcaster = TransformBroadcaster(self) if self.publish_tf else None

        # Best-effort on both: a best-effort subscriber accepts a reliable
        # publisher, and the ros_gz bridges are not consistent about which they
        # offer. The other direction would silently never connect.
        self.create_subscription(CameraInfo, self.get_parameter('camera_info_topic').value,
                                 self.on_camera_info, qos_profile_sensor_data)
        self.create_subscription(Image, self.get_parameter('image_topic').value,
                                 self.on_image, qos_profile_sensor_data)

        self.get_logger().info(
            f"aruco_detector up: {dictionary_name}, marker side {self.marker_length:.3f} m, "
            f"image {self.get_parameter('image_topic').value}")

    def on_camera_info(self, msg):
        k = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        if k[0, 0] <= 0.0:
            if not self.warned_no_info:
                self.get_logger().error(
                    'camera_info has fx <= 0, so no pose can be solved. The Gazebo '
                    'sensor needs an explicit <lens><intrinsics> block.')
                self.warned_no_info = True
            return
        self.camera_matrix = k
        self.dist_coeffs = np.array(msg.d, dtype=np.float64).reshape(-1, 1) \
            if len(msg.d) else np.zeros((5, 1))

    def on_image(self, msg):
        if self.camera_matrix is None:
            return

        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _rejected = self.detect(gray)

        out = MarkerArray()
        out.header = msg.header
        transforms = []

        if ids is not None and len(ids):
            for marker_corners, marker_id in zip(corners, ids.ravel()):
                image_points = marker_corners.reshape(-1, 2).astype(np.float64)
                ok, rvec, tvec = cv2.solvePnP(
                    self.object_points, image_points,
                    self.camera_matrix, self.dist_coeffs,
                    flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if not ok:
                    continue

                marker = Marker()
                marker.header = msg.header
                marker.id = int(marker_id)
                marker.pose.pose.position.x = float(tvec[0])
                marker.pose.pose.position.y = float(tvec[1])
                marker.pose.pose.position.z = float(tvec[2])
                qx, qy, qz, qw = _rvec_to_quaternion(rvec)
                marker.pose.pose.orientation.x = qx
                marker.pose.pose.orientation.y = qy
                marker.pose.pose.orientation.z = qz
                marker.pose.pose.orientation.w = qw

                # Range-squared translation variance, generous rotation
                # variance. A single square tag is far better at telling you
                # where it is than which way it faces, especially head-on where
                # the pose flips between two near-equal solutions.
                range_m = float(np.linalg.norm(tvec))
                lin_var = (0.02 * max(range_m, 0.5)) ** 2
                for axis in range(3):
                    marker.pose.covariance[axis * 7] = lin_var
                    marker.pose.covariance[21 + axis * 7] = 0.25
                marker.confidence = 1.0
                out.markers.append(marker)

                if self.tf_broadcaster is not None:
                    tf = TransformStamped()
                    tf.header = msg.header
                    tf.child_frame_id = f'aruco_{int(marker_id)}'
                    tf.transform.translation.x = marker.pose.pose.position.x
                    tf.transform.translation.y = marker.pose.pose.position.y
                    tf.transform.translation.z = marker.pose.pose.position.z
                    tf.transform.rotation = marker.pose.pose.orientation
                    transforms.append(tf)

        self.markers_pub.publish(out)
        if transforms:
            self.tf_broadcaster.sendTransform(transforms)

        if self.debug_pub is not None:
            if ids is not None and len(ids):
                cv2.aruco.drawDetectedMarkers(frame, corners, ids)
                for row, marker in enumerate(out.markers):
                    p = marker.pose.pose.position
                    cv2.putText(frame, f'{marker.id}: {np.hypot(p.x, p.z):.2f} m',
                                (10, 24 + 22 * row),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            debug = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
            debug.header = msg.header
            self.debug_pub.publish(debug)


def main():
    rclpy.init()
    node = ArucoDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
