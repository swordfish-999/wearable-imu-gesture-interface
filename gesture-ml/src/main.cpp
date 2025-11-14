// Streams ax,ay,az,gx,gy,gz at ~100 Hz for ML data collection
#include <Wire.h>
#include <MPU6050.h>

MPU6050 mpu;
unsigned long lastMs = 0;
const float ACCEL_SCALE = 16384.0f; // LSB/g for +/-2g
const float GYRO_SCALE = 16.4f;     // LSB/(deg/s) for +/-2000 deg/s
int16_t ax, ay, az, gx, gy, gz;

void setup() {
  Serial.begin(115200);
  Wire.begin();
  mpu.initialize();
  if (!mpu.testConnection()) {
    Serial.println("ERR:MPU");
    while (1) {}
  }
  mpu.setFullScaleGyroRange(MPU6050_GYRO_FS_2000);
  mpu.setFullScaleAccelRange(MPU6050_ACCEL_FS_2);
  mpu.CalibrateGyro(6);
  mpu.CalibrateAccel(6);
  Serial.println("# ax,ay,az,gx,gy,gz");
}

void loop() {
  unsigned long ms = millis();
  if (ms - lastMs < 10) return; // ~100 Hz
  lastMs = ms;

  mpu.getMotion6(&ax, &ay, &az, &gx, &gy, &gz);
  Serial.print(ax / ACCEL_SCALE); Serial.print(',');
  Serial.print(ay / ACCEL_SCALE); Serial.print(',');
  Serial.print(az / ACCEL_SCALE); Serial.print(',');
  Serial.print(gx / GYRO_SCALE); Serial.print(',');
  Serial.print(gy / GYRO_SCALE); Serial.print(',');
  Serial.println(gz / GYRO_SCALE);
}
