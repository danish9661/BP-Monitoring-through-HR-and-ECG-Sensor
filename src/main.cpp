#include <Arduino.h>
#include <vector>
#include <numeric>
#include <cmath>

// TFLite Includes
// Make sure "tanakamasayuki/TensorFlowLite_ESP32" is in platformio.ini
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

// ==========================================
//        CONFIGURATION
// ==========================================
#define INPUT_WAVE_SIZE 500    
#define HISTORY_LEN     2000   
#define TENSOR_ARENA_SIZE 60 * 1024 

// ==========================================
//   1. MEMORY & HISTORY (PSRAM)
// ==========================================
class MemoryManager {
public:
    float *history_sbp;
    int head = 0;
    int count = 0;

    void init() {
        if(!psramInit()) {
            Serial.println("[ERR] PSRAM Failed! Check platformio.ini");
            while(1);
        }
        history_sbp = (float*) ps_malloc(HISTORY_LEN * sizeof(float));
        if (history_sbp == NULL) {
            Serial.println("[ERR] PSRAM Alloc Failed"); 
            while(1);
        }
        Serial.printf("[SYS] PSRAM History Allocated. Free: %.2f MB\n", ESP.getFreePsram()/1e6);
    }

    void add(float sbp) {
        history_sbp[head] = sbp;
        head = (head + 1) % HISTORY_LEN;
        if(count < HISTORY_LEN) count++;
    }

    float getTrend(int window) {
        if(count < window) return 0;
        float sum = 0;
        for(int i=0; i<window; i++) {
            int idx = (head - 1 - i + HISTORY_LEN) % HISTORY_LEN;
            sum += history_sbp[idx];
        }
        float current = history_sbp[(head - 1 + HISTORY_LEN) % HISTORY_LEN];
        return current - (sum / window);
    }
} mem;

// ==========================================
//   2. SQI GATEKEEPER (Noise Filter)
// ==========================================
class SQIGatekeeper {
public:
    bool check(const std::vector<float>& data) {
        float max_v = -9999, min_v = 9999;
        for(float v : data) {
            if(v > max_v) max_v = v;
            if(v < min_v) min_v = v;
        }
        if ((max_v - min_v) < 100) return false; 
        return true;
    }
} sqi;

// ==========================================
//   3. TFLITE BP ENGINE (CRASH FIXED)
// ==========================================
class TFLiteBPEngine {
    tflite::ErrorReporter* error_reporter = nullptr;
    const tflite::Model* model = nullptr;
    tflite::MicroInterpreter* interpreter = nullptr;
    TfLiteTensor* input = nullptr;
    TfLiteTensor* output = nullptr;
    uint8_t* tensor_arena = nullptr;
    
    // Flag to skip TFLite internals when using dummy model
    bool is_simulated = true; 

public:
    struct BPResult { float sbp; float dbp; float confidence; };

    void init() {
        Serial.println("[AI] Allocating Memory...");
        tensor_arena = (uint8_t*) ps_malloc(TENSOR_ARENA_SIZE);
        if (tensor_arena == nullptr) {
            Serial.println("[AI] PSRAM Allocation Failed!");
            return;
        }

        // --- CRITICAL FIX ---
        // If we don't have a real .tflite file, we MUST NOT call TFLite functions.
        // They try to parse the array and crash if it's junk data.
        if (is_simulated) {
            Serial.println("[AI] Running in SIMULATION MODE (No real model loaded).");
            Serial.println("[AI] Skipping TFLite core initialization to prevent crash.");
            Serial.println("[SYS] TFLite Engine Online (Simulated).");
            return; 
        }

        // The code below only runs if you provide a REAL model array later
        /*
        static tflite::MicroErrorReporter micro_error_reporter;
        error_reporter = &micro_error_reporter;
        
        model = tflite::GetModel(g_real_model_data); // You need a real array here
        static tflite::AllOpsResolver resolver;
        static tflite::MicroInterpreter static_interpreter(
            model, resolver, tensor_arena, TENSOR_ARENA_SIZE, error_reporter
        );
        interpreter = &static_interpreter;
        interpreter->AllocateTensors();
        input = interpreter->input(0);
        */
    }

    BPResult infer(std::vector<float> &raw_data) {
        
        // 1. If Real Model existed, we would run this:
        if (!is_simulated && input != nullptr) {
             float max_val = 0;
            for(float v : raw_data) if(std::abs(v) > max_val) max_val = std::abs(v);
            for (int i = 0; i < INPUT_WAVE_SIZE; i++) {
                input->data.f[i] = raw_data[i] / (max_val + 0.001);
            }
            // interpreter->Invoke(); 
        }

        // 2. SIMULATION LOGIC (Safe to run)
        // We calculate "Stiffness" manually to simulate what the AI would detect
        float stiffness_feature = 0;
        for(size_t i=0; i<raw_data.size()-1 && i<100; i++) {
             stiffness_feature += std::abs(raw_data[i] - raw_data[i+1]);
        }

        BPResult res;
        // Higher stiffness (jagged wave) = Higher BP
        res.sbp = 110.0 + (stiffness_feature / 50.0); 
        res.dbp = 70.0 + (stiffness_feature / 80.0);
        res.confidence = 0.92;

        return res;
    }
};

TFLiteBPEngine aiEngine; 

// ==========================================
//   4. PRE-ECLAMPSIA ENGINE 
// ==========================================
class PreeclampsiaMonitor {
public:
    struct RiskReport { int level; String msg; float severity; };

    RiskReport analyze(float current_sbp, float current_dbp, float protein_level) {
        RiskReport r;
        float trend = mem.getTrend(10); 

        int score = 0;
        String reason = "";

        if (current_sbp >= 140) { score += 3; reason = "Hypertension"; }
        else if (current_sbp >= 130) { score += 1; reason = "Elevated BP"; }

        if (trend > 15.0) { 
            score += 3; 
            reason = (reason == "") ? "Rapid Spike" : reason + " + Spike"; 
        }

        if (protein_level > 0.5 && current_sbp > 125) {
            score += 4;
            reason = "Pre-Eclampsia Signs";
        }

        if (score >= 4) { r.level = 2; r.msg = "CRITICAL: " + reason; r.severity = 9.0; }
        else if (score >= 2) { r.level = 1; r.msg = "WARNING: " + reason; r.severity = 5.0; }
        else { r.level = 0; r.msg = "Normal"; r.severity = 1.0; }

        return r;
    }
} doctor;

// ==========================================
//   5. SIMULATOR & MAIN
// ==========================================
std::vector<float> ppg_buffer(INPUT_WAVE_SIZE);

void generatePatientData(int scenario, float &protein_out) {
    static float time_step = 0;
    time_step += 0.5;

    // Simulate "Stiffness" increasing over time
    float stiffness = (scenario == 1) ? (time_step * 2.0) : 0;
    
    for(int i=0; i<INPUT_WAVE_SIZE; i++) {
        float t = i * 0.1;
        ppg_buffer[i] = 2000 * sin(t); 
        ppg_buffer[i] += stiffness * sin(3*t); 
        ppg_buffer[i] += (rand() % 40) - 20;
    }
    protein_out = (time_step > 15) ? 1.0 : 0.0; 
}

void setup() {
    Serial.begin(115200);
    delay(2000);
    
    Serial.println("=== MATERNAL AI SENTINEL (N16R8) ===");
    
    mem.init();      
    aiEngine.init(); 
}

void loop() {
    Serial.println("\n[SCENARIO] Patient Developing Symptoms...");

    for(int i=0; i<25; i++) {
        float protein;
        generatePatientData(1, protein); 

        if(!sqi.check(ppg_buffer)) {
            Serial.println("Noise Detected - Retrying...");
            continue;
        }

        // Run Inference
        auto bp_res = aiEngine.infer(ppg_buffer);
        
        mem.add(bp_res.sbp);
        auto risk = doctor.analyze(bp_res.sbp, bp_res.dbp, protein);

        Serial.printf("T+%02d | BP: %3.0f/%3.0f | Trend: %+5.1f | ", 
            i, bp_res.sbp, bp_res.dbp, mem.getTrend(5));
        
        if(risk.level == 0) Serial.print("[ OK ] ");
        if(risk.level == 1) Serial.print("[WARN] ");
        if(risk.level == 2) Serial.print("[CRIT] ");
        
        Serial.printf("%s (Sev: %.1f)\n", risk.msg.c_str(), risk.severity);
        
        delay(300);
    }
    
    Serial.println("--- End of Cycle ---");
    delay(5000);
}