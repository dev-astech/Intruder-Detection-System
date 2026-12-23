#include <Servo.h>

// --- Pins ---
const int PAN_PIN = 9;
const int TILT_PIN = 10;
const int PIR_PIN = 5;
const int TRIG_PIN = 6;
const int ECHO_PIN = 7;

Servo panServo;
Servo tiltServo;

unsigned long lastSensorTime = 0;
const int SENSOR_INTERVAL = 100; // Send data every 100ms

void setup() {
  Serial.begin(9600);
  
  pinMode(PIR_PIN, INPUT);
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);
  
  panServo.attach(PAN_PIN);
  tiltServo.attach(TILT_PIN);
  
  // Center servos on startup
  panServo.write(90);
  tiltServo.write(90);
}

void loop() {
  unsigned long currentMillis = millis();
  
  // 1. Send Sensor Data Periodically to Python
  if (currentMillis - lastSensorTime >= SENSOR_INTERVAL) {
    lastSensorTime = currentMillis;
    
    int pirState = digitalRead(PIR_PIN);
    long distance = getDistance();
    
    // Format: PIR,DISTANCE
    Serial.print(pirState);
    Serial.print(",");
    Serial.println(distance);
  }
  
  // 2. Read Target Coordinates from Python
  if (Serial.available() > 0) {
    String data = Serial.readStringUntil('\n');
    int commaIndex = data.indexOf(',');
    
    if (commaIndex > 0) {
      int targetX = data.substring(0, commaIndex).toInt();
      int targetY = data.substring(commaIndex + 1).toInt();

      int panAngle = map(targetX, 0, 640, 180, 0); 
      int tiltAngle = map(targetY, 0, 480, 180, 0);
      
      panServo.write(panAngle);
      tiltServo.write(tiltAngle);
    }
  }
}

long getDistance() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);
  
  long duration = pulseIn(ECHO_PIN, HIGH, 30000); // 30ms timeout (~5 meters)
  if (duration == 0) return 999; // Out of range
  
  // Convert duration to cm
  return duration * 0.034 / 2;
}
