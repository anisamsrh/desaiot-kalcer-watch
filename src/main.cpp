#include <Arduino.h>
#include <WiFi.h>
#include <ESPAsyncWebServer.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <Wire.h>
#include <HTTPClient.h>
#include <WiFiClientSecure.h>
#include <ArduinoJson.h>
#include <UniversalTelegramBot.h>
#include "projectConfiguration.h"
#include "localDashboard.h"
#include "time.h"

#include <MOVEMENT_TRACKER_inferencing.h>

// --- variabel for tinyML
#define EI_CLASSIFIER_SENSOR_AXES_COUNT 3
// array length = (Frekuensi x Durasi Detik x Sumbu)
float features[EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE]; 
size_t feature_ix = 0;
unsigned long last_sample_time = 0;
// habitually  16ms for 60Hz
const unsigned long sample_interval_ms = (unsigned long)(1000 / EI_CLASSIFIER_FREQUENCY);

// -- Variabel Pengujian
unsigned long inferenceTime = 0; // Lama waktu AI berpikir (mikro detik)
uint32_t freeRam = 0;            // Sisa RAM (bytes)

// --- Tele bot Configuration
unsigned long lastTelegramTime = 0;
const long telegramInterval = 2000;

// --- NTP Configuration
const char* ntpServer = "pool.ntp.org";
const long  gmtOffset_sec = 25200;      // 7 h * 3600 s = 25200
const int   daylightOffset_sec = 0; 

// --- WiFi Configuration
const char* ssid = WIFI_SSID;
const char* password = WIFI_PASS;

// ---- Firebase Configuration
const char* firebaseHost = FIREBASE_HOST;
const char* firebaseAuth = FIREBASE_AUTH;

// --- Pin Configuration
#define PULSE_SENSOR_PIN 34

// --- Global Objects
AsyncWebServer server(80);
Adafruit_MPU6050 mpu;
HTTPClient http;

// --- Sensor Variables
float accelX = 0, accelY = 0, accelZ = 0;
float gyroX = 0, gyroY = 0, gyroZ = 0;
float temperature = 0;

// --- Heart Rate Variables with Moving Average
const int HR_BUFFER_SIZE = 10;
int hrBuffer[HR_BUFFER_SIZE];
int hrBufferIndex = 0;
int hrBufferCount = 0;
const int threshold = 2000;
int lastBeatTime = 0;
int bpm = 0;
int bpmSmooth = 0;
bool beatDetected = false;

// --- Activity Detection Variables
String activityStatus = "Diam";
String anomalyStatus = "Normal";
float accelMagnitude = 0;
float gyroMagnitude = 0;
bool isAnomalous = false;

// --- Thresholds for Activity Detection
const float STILL_THRESHOLD = 0.5;        // m/s² - Diam
const float WALKING_THRESHOLD = 3.0;      // m/s² - Berjalan
const float RUNNING_THRESHOLD = 8.0;      // m/s² - Berlari
const float FALL_THRESHOLD = 15.0;        // m/s² - Jatuh
const float GYRO_ABNORMAL = 3.0;          // rad/s - Rotasi abnormal

// --- Moving Average Filter
const int ACCEL_BUFFER_SIZE = 20;
float accelMagBuffer[ACCEL_BUFFER_SIZE];
int accelBufferIndex = 0;

// --- Firebase Variables
unsigned long sendDataPrevMillis = 0;
const long sendDataInterval = 5000;

void sendTelegram(String message) {
  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("Mengirim Telegram...");
    
    WiFiClientSecure clientTele;
    clientTele.setInsecure(); // Wajib
    clientTele.setHandshakeTimeout(30000);

    UniversalTelegramBot bot(TELE_BOT_TOKEN, clientTele);

    // Kirim pesan. Parameter: ChatID, Pesan, ParseMode
    bool sent = bot.sendMessage(TELE_CHAT_ID, message, "");

    if (sent) {
      Serial.println("Telegram Terkirim!");
    } else {
      Serial.println("Gagal kirim Telegram.");
    }
  }
}

void runTinyML() {
  // 1. Cek apakah sudah waktunya ambil sampel (Non-Blocking)
  if (millis() - last_sample_time >= sample_interval_ms) {
    last_sample_time = millis();

    // 3. Masukkan data ke buffer (Isi array features)
    // Edge Impulse biasanya urutannya: accX, accY, accZ
    features[feature_ix++] = accelX;
    features[feature_ix++] = accelY;
    features[feature_ix++] = accelZ;

    // 4. Jika buffer SUDAH PENUH (Data durasi 2 detik terkumpul)
    if (feature_ix >= EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE) {
      unsigned long startMicros = micros();
      // --- JALANKAN INFERENCE (AI BERPIKIR) ---
      // Proses ini mungkin memakan waktu ~10-100ms (blocking sebentar)
      
      signal_t signal;
      int err = numpy::signal_from_buffer(features, EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE, &signal);
      
      ei_impulse_result_t result;
      // false = tidak pakai debug print (hemat serial monitor)
      err = run_classifier(&signal, &result, false); 
      if (err != 0) {
        Serial.printf("ERR: Classifier gagal (%d)\n", err);
        return;
      }

      unsigned long endMicros = micros();
      inferenceTime = endMicros - startMicros; // Dalam mikrodetik
      freeRam = ESP.getFreeHeap();             // Cek sisa RAM saat ini

      // Debugging ke Serial Monitor (Biar kelihatan di layar komputer juga)
      Serial.print("Time: "); Serial.print(inferenceTime / 1000); Serial.print(" ms | ");
      Serial.print("RAM: "); Serial.print(freeRam); Serial.println(" bytes");

      // 5. Baca Hasil Prediksi
      String bestLabel = "Unknown";
      float maxConf = 0.0;

      // Loop semua label (Diam, Jalan, Lari, Jatuh)
      for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        // Cek label mana yang nilainya paling tinggi
        if (result.classification[i].value > maxConf) {
          maxConf = result.classification[i].value;
          bestLabel = String(result.classification[i].label);
        }
      }

      // 6. Update Status Global
      // Filter keyakinan: Kalau ragu-ragu (< 0.6), jangan ubah status
      if (maxConf > 0.6) {
        activityStatus = bestLabel; // Update status untuk Web/Firebase
        
        // --- LOGIKA KHUSUS JATUH ---
        if (bestLabel == "jatuh" && maxConf > 0.8) { // Harus sangat yakin (> 80%)
           anomalyStatus = "JATUH TERDETEKSI (AI)";
           
           // Kirim Telegram (Pake Cooldown)
           if (millis() - lastTelegramTime > telegramInterval) {
             sendTelegram("⚠️ PERINGATAN: AI Mendeteksi Pengguna JATUH!");
             lastTelegramTime = millis();
           }
        } else {
           anomalyStatus = "Normal";
        }
      }

      // 7. Reset Index Buffer (Mulai kumpulkan data dari nol lagi)
      feature_ix = 0;
    }
  }
}

String getCurrentTime() {
  struct tm timeinfo;
  // Coba ambil waktu. Jika gagal (belum sync), kembalikan string kosong atau error
  if(!getLocalTime(&timeinfo)){
    Serial.println("Gagal mendapatkan waktu (NTP belum sync)");
    return "1970-01-01 00:00:00"; // Waktu default UNIX
  }
  
  // Format waktu ke String: Tahun-Bulan-Tanggal Jam:Menit:Detik
  char timeStringBuff[50];
  strftime(timeStringBuff, sizeof(timeStringBuff), "%Y-%m-%d %H:%M:%S", &timeinfo);
  
  return String(timeStringBuff);
}

// Heart Rate Moving Average Function
int getSmoothedHeartRate() {
  if (hrBufferCount == 0) return 0;
  
  long sum = 0;
  for (int i = 0; i < hrBufferCount; i++) {
    sum += hrBuffer[i];
  }
  return sum / hrBufferCount;
}

// Check HR Stability
bool isHeartRateStable() {
  if (hrBufferCount < 5) return true;
  
  // Calculate standard deviation
  float mean = getSmoothedHeartRate();
  float variance = 0;
  
  for (int i = 0; i < hrBufferCount; i++) {
    variance += pow(hrBuffer[i] - mean, 2);
  }
  variance /= hrBufferCount;
  float stdDev = sqrt(variance);
  
  return stdDev < 10; // Stable if std dev < 10 bpm
}

// Activity Detection Function
void detectActivity() {
  // Calculate acceleration magnitude (total acceleration)
  accelMagnitude = sqrt(accelX*accelX + accelY*accelY + accelZ*accelZ);
  
  // Remove gravity (9.8 m/s²)
  accelMagnitude = abs(accelMagnitude - 9.8);
  
  // Calculate gyro magnitude (rotation intensity)
  gyroMagnitude = sqrt(gyroX*gyroX + gyroY*gyroY + gyroZ*gyroZ);
  
  // Moving average for acceleration
  accelMagBuffer[accelBufferIndex] = accelMagnitude;
  accelBufferIndex = (accelBufferIndex + 1) % ACCEL_BUFFER_SIZE;
  
  float avgAccel = 0;
  for (int i = 0; i < ACCEL_BUFFER_SIZE; i++) {
    avgAccel += accelMagBuffer[i];
  }
  avgAccel /= ACCEL_BUFFER_SIZE;
  
  // Anomaly Detection
  isAnomalous = false;
  
  // Fall Detection
  if (accelMagnitude > FALL_THRESHOLD) {
    anomalyStatus = "Jatuh Terdeteksi!";
    isAnomalous = true;

    // Cek Cooldown
    if (millis() - lastTelegramTime > telegramInterval) {
      String msg = "⚠️ *BAHAYA TERDETEKSI*\n\n";
      msg += "Pengguna Kalcer Watch terdeteksi JATUH!\n";
      msg += "Waktu: " + getCurrentTime() + "\n"; // Menggunakan fungsi waktu yang kita buat sebelumnya
      msg += "Intensitas: " + String(accelMagnitude) + " m/s²\n";
      msg += "Segera periksa kondisi pengguna.";
      
      sendTelegram(msg);
      lastTelegramTime = millis();
    }
  }
  // Abnormal Rotation
  else if (gyroMagnitude > GYRO_ABNORMAL) {
    anomalyStatus = "Rotasi Abnormal!";
    isAnomalous = true;

    // Cek Cooldown
    if (millis() - lastTelegramTime > telegramInterval) {
      String msg = "⚠️ *HATI-HATI!*\n\n";
      msg += "Pengguna Kalcer Watch terdeteksi melakukan gerakan TIDAK BIASA!\n";
      msg += "Waktu: " + getCurrentTime() + "\n"; // Menggunakan fungsi waktu yang kita buat sebelumnya
      msg += "Intensitas: " + String(accelMagnitude) + " m/s²\n";
      msg += "Segera periksa kondisi pengguna.";
      
      sendTelegram(msg);
      lastTelegramTime = millis();
    }
  }
  // Sudden Movement
  else if (accelMagnitude > 10.0 && avgAccel < 2.0) {
    anomalyStatus = "Gerakan Mendadak!";
    isAnomalous = true;
  }
  else {
    anomalyStatus = "Normal";
  }
  
  // Activity Classification
  if (avgAccel < STILL_THRESHOLD) {
    activityStatus = "Diam";
  }
  else if (avgAccel < WALKING_THRESHOLD) {
    activityStatus = "Berjalan";
  }
  else if (avgAccel < RUNNING_THRESHOLD) {
    activityStatus = "Berlari";
  }
  else {
    activityStatus = "Gerakan Intens";
  }
}

void sendToFirebase() {
  if (WiFi.status() == WL_CONNECTED) {
    WiFiClientSecure client;
    client.setInsecure();
    client.setTimeout(10000);

    JsonDocument doc;
    doc["heartRate"] = bpmSmooth;
    doc["hrStable"] = isHeartRateStable();
    doc["temperature"] = temperature;
    doc["activity"] = activityStatus;
    doc["anomaly"] = anomalyStatus;
    doc["isAnomalous"] = isAnomalous;
    doc["magnitude"] = accelMagnitude;
    
    JsonObject accel = doc.createNestedObject("accelerometer");
    accel["x"] = accelX;
    accel["y"] = accelY;
    accel["z"] = accelZ;
    
    JsonObject gyro = doc.createNestedObject("gyroscope");
    gyro["x"] = gyroX;
    gyro["y"] = gyroY;
    gyro["z"] = gyroZ;
    
    doc["timestamp"] = getCurrentTime();
    
    String jsonString;
    serializeJson(doc, jsonString);
    
    String url = String(firebaseHost) + "/sensorData/current.json";
    if (strlen(firebaseAuth) > 0) {
      url += "?auth=" + String(firebaseAuth);
    }
    
    if (http.begin(client, url)) {
      http.addHeader("Content-Type", "application/json");
      int httpCode = http.PUT(jsonString); // <--- PUT (Timpa)
      if (httpCode > 0) {
        Serial.printf("Firebase: %d | Activity: %s | Anomaly: %s\n", 
                      httpCode, activityStatus.c_str(), anomalyStatus.c_str());
      }
      http.end(); 
    }
    http.begin(client, url);
    http.addHeader("Content-Type", "application/json");
    
    int httpCode = http.PUT(jsonString);
    
    
    
    http.end();

    String urlHistory = String(firebaseHost) + "/sensorData/history.json";
    if (strlen(firebaseAuth) > 0) urlHistory += "?auth=" + String(firebaseAuth);

    if (http.begin(client, urlHistory)) {
      http.addHeader("Content-Type", "application/json");
      int httpCode = http.POST(jsonString); 
      if (httpCode > 0) {
        Serial.println("Push History: OK");
      } else {
        Serial.println("Push History: FAIL");
      }
      http.end();
    }
  }
}

void setup() {
  Serial.begin(115200);
  Wire.begin();
  
  // Initialize buffers
  for (int i = 0; i < HR_BUFFER_SIZE; i++) hrBuffer[i] = 0;
  for (int i = 0; i < ACCEL_BUFFER_SIZE; i++) accelMagBuffer[i] = 0;
  
  Serial.println("Initializing MPU6050...");
  if (!mpu.begin()) {
    Serial.println("Failed to find MPU6050 chip");
    while (1) delay(10);
  }
  Serial.println("MPU6050 Found!");
  
  mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
  mpu.setGyroRange(MPU6050_RANGE_500_DEG);
  mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);
  
  Serial.println("Connecting to WiFi...");
  // if (!WiFi.config(LOCAL_IP, LOCAL_GATEWAY, LOCAL_SUBNET, PRIMARY_DNS, SECONDARY_DNS)) {
  //   Serial.println("STA Failed to configure");
  // };
  WiFi.begin(ssid, password);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.println("Menginisialisasi NTP...");
  configTime(gmtOffset_sec, daylightOffset_sec, ntpServer);
  
  // Tunggu sebentar agar waktu tersinkronisasi (opsional tapi disarankan)
  struct tm timeinfo;
  if (getLocalTime(&timeinfo)) {
    Serial.println("Waktu tersinkronisasi!");
    Serial.println(getCurrentTime());
  } else {
    Serial.println("Sinkronisasi waktu masih berjalan di background...");
  }

  Serial.println("\nWiFi Connected!");
  Serial.print("IP Address: ");
  Serial.println(WiFi.localIP());
  Serial.print("Gateway Sebenarnya: ");
  Serial.println(WiFi.gatewayIP());
  Serial.print("Subnet Mask: ");
  Serial.println(WiFi.subnetMask());
  Serial.print("DNS Router: ");
  Serial.println(WiFi.dnsIP());
  
  server.on("/", HTTP_GET, [](AsyncWebServerRequest *request){
    request->send_P(200, "text/html", DASHBOARD_HTML);
  });
  
  server.on("/data", HTTP_GET, [](AsyncWebServerRequest *request){
    String json = "{";
    json += "\"heartRate\":" + String(bpmSmooth) + ",";
    json += "\"hrStable\":" + String(isHeartRateStable() ? "true" : "false") + ",";
    json += "\"accelX\":" + String(accelX) + ",";
    json += "\"accelY\":" + String(accelY) + ",";
    json += "\"accelZ\":" + String(accelZ) + ",";
    json += "\"gyroX\":" + String(gyroX) + ",";
    json += "\"gyroY\":" + String(gyroY) + ",";
    json += "\"gyroZ\":" + String(gyroZ) + ",";
    json += "\"temp\":" + String(temperature) + ",";
    json += "\"activity\":\"" + activityStatus + "\",";
    json += "\"anomaly\":\"" + anomalyStatus + "\",";
    json += "\"magnitude\":" + String(accelMagnitude);
    json += "}";
    request->send(200, "application/json", json);
  });
  
  server.begin();
  Serial.println("HTTP server started");
  Serial.println("Open: http://" + WiFi.localIP().toString());
}

void loop() {
  // Read Pulse Sensor
  int sensorValue = analogRead(PULSE_SENSOR_PIN);
  
  if (sensorValue > threshold && !beatDetected) {
    beatDetected = true;
    int currentTime = millis();
    if (lastBeatTime > 0) {
      int interval = currentTime - lastBeatTime;
      bpm = 60000 / interval;
      
      // Filter valid BPM
      if (bpm >= 40 && bpm <= 200) {
        hrBuffer[hrBufferIndex] = bpm;
        hrBufferIndex = (hrBufferIndex + 1) % HR_BUFFER_SIZE;
        if (hrBufferCount < HR_BUFFER_SIZE) hrBufferCount++;
        
        bpmSmooth = getSmoothedHeartRate();
      }
    }
    lastBeatTime = currentTime;
  }
  
  if (sensorValue < threshold) {
    beatDetected = false;
  }
  
  // Read MPU6050
  sensors_event_t a, g, temp;
  mpu.getEvent(&a, &g, &temp);
  
  accelX = a.acceleration.x;
  accelY = a.acceleration.y;
  accelZ = a.acceleration.z;
  
  gyroX = g.gyro.x;
  gyroY = g.gyro.y;
  gyroZ = g.gyro.z;
  
  temperature = temp.temperature;
  
  // Detect Activity & Anomaly
  // detectActivity();
  runTinyML();
  
  // Send to Firebase
  if (millis() - sendDataPrevMillis > sendDataInterval || sendDataPrevMillis == 0) {
    sendDataPrevMillis = millis();
    sendToFirebase();
  }
  
  delay(50);
}