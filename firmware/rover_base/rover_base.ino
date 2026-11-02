/*
  rover_base.ino -- motor-controller side of scripts/rover_bridge.py (basic).

  Board: classic ESP32 (Arduino core 2.x or 3.x). Skid steer: the motors on each
  side are wired in parallel to one driver channel.

  Driver: Cytron MDD10A, sign-magnitude. PWM1/DIR1 = left, PWM2/DIR2 = right,
  3.3 V logic is fine, PWM at 20 kHz (its limit, and above hearing).

  WIRING RULES FOR THIS BOARD
  - Share GND between the ESP32 and the MDD10A.
  - Encoder signals must be 3.3 V at the pin. ESP32 inputs are NOT 5 V tolerant:
    a 5 V push-pull encoder needs a level shifter or divider. Open-collector
    encoders can use the internal pull-ups set here.
  - Put 10 k pull-downs on both PWM lines: the pins float during reset, and the
    MDD10A must not see that as a drive command.
  - Avoid GPIO 6-11 (flash), 1/3 (USB serial), 0/2/5/12/15 (boot straps) and
    14 (toggles at boot). 34-39 are input-only and have no pull-ups.

  Protocol, 115200 baud, ASCII lines:
    in   "V <left m/s> <right m/s>"   target wheel speeds
         "S"                          stop now
    out  "E <left ticks> <right ticks>"  cumulative counts, every 20 ms
         "I <text>"                   info

  WATCHDOG: no valid line for WATCHDOG_MS -> motors off. The bridge sends
  "V ..." at 20 Hz even when stopped, so this only trips when the link or the
  host is gone.

  CONTROL: with HAVE_ENCODERS 1 a PI loop holds each side's speed; with 0 the
  PWM is just proportional to the command (open loop, set MAX_SPEED_MPS to the
  measured top speed at full PWM). Fill in every constant below for YOUR rover
  and test with the wheels off the ground.
*/

#ifndef ARDUINO_ARCH_ESP32
#error "rover_base.ino targets the ESP32 (LEDC PWM, its own pin map)"
#endif

// ------------------------------------------------------------ configuration
#define HAVE_ENCODERS 1

const int PWM_L = 25, DIR_L = 26;      // MDD10A PWM1, DIR1
const int PWM_R = 32, DIR_R = 33;      // MDD10A PWM2, DIR2
const int ENC_LA = 18, ENC_LB = 19;
const int ENC_RA = 21, ENC_RB = 22;
const bool INVERT_L = false, INVERT_R = true;   // right side usually mirrored
const bool INVERT_ENC_L = false, INVERT_ENC_R = true;

const float WHEEL_RADIUS = 0.0845;      // m, cac_bot (match rover_bridge wheel_radius)
const float TICKS_PER_REV = 1440.0;     // PLACEHOLDER: per WHEEL rev, x1 decoding as below (match ticks_per_rev)
const float MAX_SPEED_MPS = 0.40;       // PLACEHOLDER: wheel speed at PWM 255, measured
const int MAX_PWM = 80;                 // of 255. Bench cap: a wrong encoder sign or tick count
                                        // makes the PI loop run away. Raise once both are proven.
const int PWM_HZ = 20000, PWM_BITS = 8;
const unsigned long WATCHDOG_MS = 500;
const unsigned long REPORT_MS = 20;
const unsigned long CONTROL_MS = 20;
const float KP = 400.0, KI = 1500.0;    // PWM per (m/s) error, per (m/s*s)

// ------------------------------------------------------------------- state
volatile long ticksL = 0, ticksR = 0;
float targetL = 0, targetR = 0;
float integL = 0, integR = 0;
long prevL = 0, prevR = 0;
unsigned long lastCmd = 0, lastReport = 0, lastControl = 0;
char buf[48];
byte len = 0;

void IRAM_ATTR isrL() { bool b = digitalRead(ENC_LB); ticksL += (b ^ INVERT_ENC_L) ? -1 : 1; }
void IRAM_ATTR isrR() { bool b = digitalRead(ENC_RB); ticksR += (b ^ INVERT_ENC_R) ? -1 : 1; }

// The LEDC API changed in core 3.0: pins replaced channels.
#if ESP_ARDUINO_VERSION_MAJOR >= 3
void pwmAttach(int pin, int ch) { ledcAttach(pin, PWM_HZ, PWM_BITS); }
void pwmWrite(int pin, int duty) { ledcWrite(pin, duty); }
#else
void pwmAttach(int pin, int ch) { ledcSetup(ch, PWM_HZ, PWM_BITS); ledcAttachPin(pin, ch); }
void pwmWrite(int pin, int duty) { ledcWrite(pin == PWM_L ? 0 : 1, duty); }
#endif

void setMotor(int pwmPin, int dirPin, bool invert, int pwm) {
  pwm = constrain(pwm, -MAX_PWM, MAX_PWM);
  bool fwd = (pwm >= 0) ^ invert;
  digitalWrite(dirPin, fwd ? HIGH : LOW);
  pwmWrite(pwmPin, abs(pwm));
}

void stopAll() {
  targetL = targetR = 0;
  integL = integR = 0;
  setMotor(PWM_L, DIR_L, INVERT_L, 0);
  setMotor(PWM_R, DIR_R, INVERT_R, 0);
}

void handleLine(char *s) {
  if (s[0] == 'S') { stopAll(); lastCmd = millis(); return; }
  if (s[0] == 'V' && s[1] == ' ') {
    char *end;
    float l = strtod(s + 2, &end);
    if (end == s + 2) return;
    float r = strtod(end, &end);
    targetL = constrain(l, -MAX_SPEED_MPS, MAX_SPEED_MPS);
    targetR = constrain(r, -MAX_SPEED_MPS, MAX_SPEED_MPS);
    lastCmd = millis();
  }
}

void readSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (len) { buf[len] = 0; handleLine(buf); len = 0; }
    } else if (len < sizeof(buf) - 1) {
      buf[len++] = c;
    } else {
      len = 0;     // overlong line: drop it
    }
  }
}

void control(float dt) {
#if HAVE_ENCODERS
  long l = ticksL, r = ticksR;     // aligned 32-bit reads are atomic on the ESP32
  float mPerTick = 2.0 * PI * WHEEL_RADIUS / TICKS_PER_REV;
  float vL = (l - prevL) * mPerTick / dt, vR = (r - prevR) * mPerTick / dt;
  prevL = l; prevR = r;
  float eL = targetL - vL, eR = targetR - vR;
  integL = constrain(integL + eL * dt, -0.2, 0.2);
  integR = constrain(integR + eR * dt, -0.2, 0.2);
  // feed-forward + PI
  int pwmL = targetL / MAX_SPEED_MPS * 255 + KP * eL + KI * integL;
  int pwmR = targetR / MAX_SPEED_MPS * 255 + KP * eR + KI * integR;
  if (targetL == 0 && fabs(vL) < 0.02) { pwmL = 0; integL = 0; }
  if (targetR == 0 && fabs(vR) < 0.02) { pwmR = 0; integR = 0; }
#else
  int pwmL = targetL / MAX_SPEED_MPS * 255;
  int pwmR = targetR / MAX_SPEED_MPS * 255;
#endif
  setMotor(PWM_L, DIR_L, INVERT_L, pwmL);
  setMotor(PWM_R, DIR_R, INVERT_R, pwmR);
}

void setup() {
  pinMode(DIR_L, OUTPUT); pinMode(DIR_R, OUTPUT);
  pwmAttach(PWM_L, 0); pwmAttach(PWM_R, 1);
  stopAll();
#if HAVE_ENCODERS
  pinMode(ENC_LA, INPUT_PULLUP); pinMode(ENC_LB, INPUT_PULLUP);
  pinMode(ENC_RA, INPUT_PULLUP); pinMode(ENC_RB, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(ENC_LA), isrL, RISING);
  attachInterrupt(digitalPinToInterrupt(ENC_RA), isrR, RISING);
#endif
  Serial.begin(115200);
  Serial.println("I rover_base ready");
}

void loop() {
  readSerial();
  unsigned long now = millis();
  if (now - lastCmd > WATCHDOG_MS) {
    if (targetL != 0 || targetR != 0) Serial.println("I watchdog stop");
    stopAll();
  }
  if (now - lastControl >= CONTROL_MS) {
    control((now - lastControl) / 1000.0);
    lastControl = now;
  }
#if HAVE_ENCODERS
  if (now - lastReport >= REPORT_MS) {
    long l = ticksL, r = ticksR;
    Serial.print("E "); Serial.print(l); Serial.print(' '); Serial.println(r);
    lastReport = now;
  }
#endif
}
