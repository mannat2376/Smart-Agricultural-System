/**
 * Smart Agricultural Drone Firmware
 * Target: ESP32 + MPU6050 IMU + Servo (PWM) + MQTT Companion Link
 * Author: Mannat Singh
 *
 * This firmware coordinates drone seed dispensing and automated chemical
 * treatment systems based on real-time disease detections from the companion CPU.
 */

#include <WiFi.h>
#include <PubSubClient.h>
#include <ESP32Servo.h>

// ── Pin Configuration ──────────────────────────────────────────────────
#define SERVO_PIN        18
#define LED_INDICATOR    2
#define BATTERY_PIN      34

// ── Network Configuration ──────────────────────────────────────────────
const char* ssid     = "AgriDroneNet";
const char* password = "agridrone_secure_wpa2";
const char* mqtt_server = "192.168.1.100"; // Companion IP (Raspberry Pi/Jetson Nano)

WiFiClient espClient;
PubSubClient client(espClient);
Servo dispenserServo;

// ── Global Variables ───────────────────────────────────────────────────
int servoPos = 90; // Default locked state
bool isDispensing = false;
unsigned long lastTelemetryTime = 0;
const unsigned long telemetryInterval = 1000; // 1Hz telemetry updates

// ── Function Declarations ──────────────────────────────────────────────
void setupWiFi();
void callback(char* topic, byte* payload, unsigned int length);
void reconnect();
float getBatteryVoltage();
void triggerDispenser(int seconds);

void setup() {
  Serial.begin(115200);
  pinMode(LED_INDICATOR, OUTPUT);
  pinMode(BATTERY_PIN, INPUT);

  // Configure Servo
  ESP32PWM::allocateTimer(0);
  ESP32PWM::allocateTimer(1);
  ESP32PWM::allocateTimer(2);
  dispenserServo.setPeriodHertz(50); // Standard 50Hz servo
  dispenserServo.attach(SERVO_PIN, 500, 2400);
  dispenserServo.write(servoPos); // Close dispenser valve

  setupWiFi();
  client.setServer(mqtt_server, 1883);
  client.setCallback(callback);
}

void loop() {
  if (!client.connected()) {
    reconnect();
  }
  client.loop();

  // Send Telemetry at 1Hz
  unsigned long now = millis();
  if (now - lastTelemetryTime > telemetryInterval) {
    lastTelemetryTime = now;
    
    float battery = getBatteryVoltage();
    char msg[128];
    snprintf(msg, sizeof(msg), 
      "{\"device_id\":\"esp32_drone\",\"battery_V\":%.2f,\"dispenser_status\":\"%s\",\"servo_pos\":%d}",
      battery, isDispensing ? "ACTIVE" : "IDLE", servoPos
    );
    
    client.publish("drone/telemetry", msg);
    Serial.print("📡 Telemetry sent: ");
    Serial.println(msg);
  }
}

void setupWiFi() {
  delay(10);
  Serial.println();
  Serial.print("Connecting to WiFi network: ");
  Serial.println(ssid);

  WiFi.begin(ssid, password);
  
  // Wait for connection with timeout
  int retries = 0;
  while (WiFi.status() != WL_CONNECTED && retries < 20) {
    delay(500);
    Serial.print(".");
    retries++;
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\n✅ WiFi connected.");
    Serial.print("IP address: ");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println("\n⚠️ WiFi Connection Failed (Running in offline fallback mode)");
  }
}

// ── Handle MQTT Commands from Companion Edge AI ────────────────────────
void callback(char* topic, byte* payload, unsigned int length) {
  Serial.print("📩 Command received on [");
  Serial.print(topic);
  Serial.print("]: ");
  
  String msg = "";
  for (int i = 0; i < length; i++) {
    msg += (char)payload[i];
  }
  Serial.println(msg);

  // Trigger dispenser when "TREAT_INFECTION" or "DISPENSE_SEED" command is parsed
  if (msg.indexOf("TREAT_INFECTION") >= 0 || msg.indexOf("DISPENSE_SEED") >= 0) {
    int duration = 3; // Default 3s spray/dispense
    if (msg.indexOf("duration") >= 0) {
      // Basic manual JSON parsing
      int durIdx = msg.indexOf("duration") + 10;
      duration = msg.substring(durIdx, durIdx + 2).toInt();
    }
    triggerDispenser(duration);
  }
}

void reconnect() {
  int attempts = 0;
  while (!client.connected() && attempts < 3) {
    Serial.print("Connecting to MQTT server... ");
    // Attempt connection
    if (client.connect("AgriDroneESP32")) {
      Serial.println("connected. ✅");
      // Subscribe to drone commands
      client.subscribe("drone/commands");
    } else {
      Serial.print("failed, rc=");
      Serial.print(client.state());
      Serial.println(" trying again in 2 seconds");
      delay(2000);
      attempts++;
    }
  }
}

float getBatteryVoltage() {
  // ADC mapping for ESP32 voltage divider (12V battery scaled to 3.3V max input)
  int raw = analogRead(BATTERY_PIN);
  float voltage = (raw / 4095.0) * 3.3 * 4.0; // Multiplying by 4 for voltage divider
  return voltage;
}

void triggerDispenser(int seconds) {
  Serial.print("🚀 Triggering Seed/Chemical Dispenser for ");
  Serial.print(seconds);
  Serial.println(" seconds.");
  
  isDispensing = true;
  digitalWrite(LED_INDICATOR, HIGH);
  
  // Open gate/valve (180 degrees)
  servoPos = 180;
  dispenserServo.write(servoPos);
  
  delay(seconds * 1000); // Dispense duration
  
  // Close gate/valve (0 degrees)
  servoPos = 0;
  dispenserServo.write(servoPos);
  
  isDispensing = false;
  digitalWrite(LED_INDICATOR, LOW);
  Serial.println("🔒 Dispenser closed.");
}
