// const int M_L_1 = 11;
// const int M_L_2 = 10;
// const int M_R_1 = 9;
// const int M_R_2 = 6;

const int M_PINS[2][2] = {
  {11, 10},
  {6, 9}
};

const int LEFT = 0;
const int RIGHT = 1;

void setup() {
  // put your setup code here, to run once:
  Serial.begin(115200);
  pinMode(M_PINS[LEFT][0], OUTPUT);
  pinMode(M_PINS[LEFT][1], OUTPUT);
  pinMode(M_PINS[RIGHT][0], OUTPUT);
  pinMode(M_PINS[RIGHT][1], OUTPUT);

  analogWrite(M_PINS[LEFT][0], 0);
  analogWrite(M_PINS[LEFT][1], 0);
  analogWrite(M_PINS[RIGHT][0], 0);
  analogWrite(M_PINS[RIGHT][1], 0);
}

void motorControl(int m_idx, int vel){
  int abs_val = abs(vel);
  int byte_val = map(abs_val, 0, 100, 0, 255);
  if (vel >= 0){
    analogWrite(M_PINS[m_idx][0], byte_val);
    analogWrite(M_PINS[m_idx][1], 0);
  } else{
    analogWrite(M_PINS[m_idx][1], byte_val);
    analogWrite(M_PINS[m_idx][0], 0);
  }
}

void loop() {
  // put your main code here, to run repeatedly:
  if (Serial.available() > 0){
    int left_vel = Serial.parseInt();
    int right_vel = Serial.parseInt();
    Serial.print(left_vel);
    Serial.print(' ');
    Serial.println(right_vel);
    motorControl(LEFT, left_vel);
    motorControl(RIGHT, right_vel);
  }
  delay(10);
}
