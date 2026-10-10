#include <hls_stream.h>
#include <cmath>
#include <ap_axi_sdata.h>
#include <hls_math.h>
#include <stdio.h>
#include <string.h>
#include <tuple>
#include <iostream>
#include <iomanip>
#include <cstdint>
#include <cstring>
#include <cstdio>

// Hardware constraints
#define NEURONS_CAPACITY 32
#define MAX_DIM 128

// Unroll factors for optimization
#define UF1 4
#define UF2 4
#define UF_PES 4

// 1 = Dolev's original behaviour with PES online learning, 0 = inference only (our build)
#ifndef ENABLE_PES
#define ENABLE_PES 0
#endif

/**
 * Neural network accelerator core for Ultra96 FPGA.
 *
 * Implements:
 * - LIF neuron model with spike generation
 * - Ensemble encoding and decoding
 * - PES learning rule (optional)
 * - Feedback/recurrent connections (optional)
 * - Synaptic filtering
 *
 * Data flow:
 * 1. Read input stimulus
 * 2. Encode via scaled encoders -> neuron currents (J)
 * 3. Execute LIF dynamics -> spikes
 * 4. Decode spikes -> output value
 * 5. Apply learning rule (if PES enabled)
 * 6. Feed back output (if feedback enabled)
 */
void my_network(
	float input_vec[MAX_DIM],
#if ENABLE_PES
	float error_vec[MAX_DIM],
#endif
	float voltage_out[NEURONS_CAPACITY],
	float spikes_out[NEURONS_CAPACITY],
	float decoded_vec[MAX_DIM],
	float filtered_vec[MAX_DIM],
    volatile float *encoders_addr,
    volatile float *decoders_addr,
    volatile float *decoders_fb_addr,
    volatile float *bias_addr,
    float previous_voltage[NEURONS_CAPACITY],
    float refractory_time[NEURONS_CAPACITY],
    float filtered[MAX_DIM],
    int n_neurons,
    int dim,
    float dt,
    float tau_rc,
    float tau_ref,
    float min_voltage,
    float tau_synapse,
    bool pes_learn,
    float learning_rate,
    float pre_synapse,
    bool feedback,
    bool fb_transform,
    float tau_fb,
    bool reload,
    int *status
) { 
#pragma HLS INTERFACE m_axi port=encoders_addr depth=NEURONS_CAPACITY*MAX_DIM offset=slave bundle=gmem
#pragma HLS INTERFACE m_axi port=decoders_addr depth=NEURONS_CAPACITY*MAX_DIM offset=slave bundle=gmem
#pragma HLS INTERFACE m_axi port=decoders_fb_addr depth=NEURONS_CAPACITY*MAX_DIM offset=slave bundle=gmem
// #pragma HLS INTERFACE m_axi port=gain_addr depth=NEURONS_CAPACITY offset=slave bundle=gmem
#pragma HLS INTERFACE m_axi port=bias_addr depth=NEURONS_CAPACITY offset=slave bundle=gmem

// #define MAX_STEPS 15000
// #pragma HLS INTERFACE m_axi port=expm1_tbl_addr depth=MAX_STEPS*NEURONS_CAPACITY bundle=gmem_tbl
// #pragma HLS INTERFACE m_axi port=log1p_tbl_addr depth=MAX_STEPS*NEURONS_CAPACITY bundle=gmem_tbl

#pragma HLS INTERFACE s_axilite port=input_vec
#if ENABLE_PES
#pragma HLS INTERFACE s_axilite port=error_vec
#endif
#pragma HLS INTERFACE s_axilite port=voltage_out
#pragma HLS INTERFACE s_axilite port=spikes_out
#pragma HLS INTERFACE s_axilite port=decoded_vec
#pragma HLS INTERFACE s_axilite port=filtered_vec
// #pragma HLS INTERFACE axis port=debug_stream register_mode=off
// #pragma HLS INTERFACE axis port=J_stream register_mode=off
// #pragma HLS INTERFACE axis port=tmp_stream register_mode=off

#pragma HLS INTERFACE s_axilite port=n_neurons
#pragma HLS INTERFACE s_axilite port=dim
#pragma HLS INTERFACE s_axilite port=dt
#pragma HLS INTERFACE s_axilite port=tau_rc
#pragma HLS INTERFACE s_axilite port=tau_ref
#pragma HLS INTERFACE s_axilite port=min_voltage 
#pragma HLS INTERFACE s_axilite port=tau_synapse
#pragma HLS INTERFACE s_axilite port=pes_learn
#pragma HLS INTERFACE s_axilite port=learning_rate
#pragma HLS INTERFACE s_axilite port=pre_synapse
#pragma HLS INTERFACE s_axilite port=feedback
#pragma HLS INTERFACE s_axilite port=fb_transform
#pragma HLS INTERFACE s_axilite port=tau_fb
#pragma HLS INTERFACE s_axilite port=previous_voltage
#pragma HLS INTERFACE s_axilite port=refractory_time
#pragma HLS INTERFACE s_axilite port=filtered
#pragma HLS INTERFACE s_axilite port=reload
#pragma HLS INTERFACE s_axilite port=status
#pragma HLS INTERFACE s_axilite port=return
#pragma HLS pipeline off

// Refuse sizes the core was not built for, instead of indexing past its arrays.
if (n_neurons < 1 || n_neurons > NEURONS_CAPACITY) { *status = 1; return; }
if (dim < 1 || dim > MAX_DIM)                      { *status = 2; return; }
*status = 0;

// One-time initialization flag
static bool build = true;

// Static state arrays (preserved across calls)
static float encoders[NEURONS_CAPACITY * MAX_DIM];
static float decoders[NEURONS_CAPACITY * MAX_DIM] = {0};
static float decoders_fb[NEURONS_CAPACITY * MAX_DIM] = {0};
static float bias[NEURONS_CAPACITY];               // copy of the bias, loaded once in "if (build)"
float J_input[NEURONS_CAPACITY];                   // input current, recomputed every timestep

float spike[NEURONS_CAPACITY] = {0};
float local_input[MAX_DIM];
float local_error[MAX_DIM];
static float local_fb[MAX_DIM] = {0};
float decoded_out[MAX_DIM] = {0};
float decoded_fb_out[MAX_DIM] = {0};

// PES learning state
static float pes_pre_sig[NEURONS_CAPACITY] = {0};

// Pre-computed constants
static float inv_dt;
static float inv_tau_rc;
static float filt_alpha;
static float pes_alpha;
static float pes_filt_alpha_a;
static float pes_filt_alpha_b;
static float fb_filt_alpha_a;
static float fb_filt_alpha_b;

if (build || reload){
    inv_tau_rc = 1.0f / tau_rc;
    inv_dt = 1.0f / dt;
    // lif0 = -inv_tau_rc;
    // memcpy(max_rates, (const float*)max_rates_addr, NEURONS_CAPACITY*sizeof(float));
    // memcpy(intercepts, (const float*)intercepts_addr, NEURONS_CAPACITY*sizeof(float));

    // memcpy(gain, (const float*)gain_addr, NEURONS_CAPACITY*sizeof(float));
    memcpy(bias, (const float*)bias_addr, NEURONS_CAPACITY*sizeof(float));

    read_encoders_opt:
    for (int d = 0; d < dim; d++) {
        #pragma HLS LOOP_TRIPCOUNT min=MAX_DIM max=MAX_DIM
        #pragma HLS PIPELINE off
        for (int n = 0; n < n_neurons; n++) {
            #pragma HLS LOOP_TRIPCOUNT min=NEURONS_CAPACITY max=NEURONS_CAPACITY
            #pragma HLS PIPELINE off
            int src_idx = n * dim + d;
            int dst_idx = d * NEURONS_CAPACITY + n;
            float val = encoders_addr[src_idx];
            encoders[dst_idx] = val;
        }
    }

    read_decoders_opt:
    for (int n = 0; n < n_neurons; n++) {
        #pragma HLS LOOP_TRIPCOUNT min=1 max=NEURONS_CAPACITY
        for (int d = 0; d < dim; d++) {
            #pragma HLS LOOP_TRIPCOUNT min=1 max=MAX_DIM
            #pragma HLS PIPELINE off
            int src_idx = d * n_neurons + n;
            int dst_idx = n * MAX_DIM + d;
            decoders[dst_idx] = decoders_addr[src_idx];
            }
        }
    if (pes_learn){
        pes_alpha = -learning_rate * dt / n_neurons;
        if (pre_synapse > 0){           
            pes_filt_alpha_a =  hls::expf(-dt / pre_synapse);
            pes_filt_alpha_b = -hls::expm1f(-dt / pre_synapse);
        }
    }
    
    if (feedback){
        read_feedback_decoders:
        for (int n = 0; n < n_neurons; n++) {
            #pragma HLS LOOP_TRIPCOUNT min=1 max=NEURONS_CAPACITY
            for (int d = 0; d < dim; d++) {
                #pragma HLS LOOP_TRIPCOUNT min=1 max=MAX_DIM
                #pragma HLS PIPELINE off
                int src_idx = d * n_neurons + n;
                int dst_idx = n * MAX_DIM + d;
                decoders_fb[dst_idx] = decoders_fb_addr[src_idx];
                }
            }
        if (tau_fb > 0){           
            fb_filt_alpha_a =  hls::expf(-dt / tau_fb);
            fb_filt_alpha_b = -hls::expm1f(-dt / tau_fb);
        }
        // if (tau_fb > 0){
        //     fb_alpha = 1.0f - hls::expf(-dt / tau_fb);
        // }
    }
    if (tau_synapse > 0){
        filt_alpha = -hls::expm1f(-dt / tau_synapse);
    }
    
    for (int i = 0; i < MAX_DIM; i++) local_fb[i] = 0.0f;               // feedback state
    for (int i = 0; i < NEURONS_CAPACITY; i++) pes_pre_sig[i] = 0.0f;   // PES activity filter
    build = false;        
}




if (feedback){
    input_fb_sum_loop: for (int i = 0; i < dim; i++){
        #pragma HLS LOOP_TRIPCOUNT min = MAX_DIM max = MAX_DIM
        #pragma HLS PIPELINE II=1
    	local_input[i] = input_vec[i] + local_fb[i];
        if (i == dim - 1){
            break;     
        }
}
} else {
    input_read_loop: for (int i = 0; i < dim; i++){
        #pragma HLS LOOP_TRIPCOUNT min = MAX_DIM max = MAX_DIM
        #pragma HLS PIPELINE II=1
    	local_input[i] = input_vec[i];
        if (i == dim - 1){
            break;     
        }
}
}  


// hls::axis<float, 0, 0, 0> debug_data;
// debug_data.keep = 0b1111;
// debug_data.strb = 0b0000;
// debug_data.last = 0;

// debug_stream_out_write_loop:
// for (int i = 0; i < dim; i++){
//     #pragma HLS LOOP_TRIPCOUNT min=1 max=MAX_DIM
//     #pragma HLS PIPELINE II=1

//     if (i == dim - 1){
//         debug_data.last   = 1;   
//     }
//     debug_data.data = local_input[i];
//     debug_stream.write(debug_data);
// }

bias_loop:
for (int n = 0; n < n_neurons; ++n) {
    #pragma HLS PIPELINE II=1
    #pragma HLS LOOP_TRIPCOUNT min=MAX_DIM max=MAX_DIM
    J_input[n] = bias[n];
}

encoding_neuron_loop:
for (int d = 0; d < dim; d++) {
    #pragma HLS LOOP_TRIPCOUNT min=MAX_DIM max=MAX_DIM

    float l = local_input[d];

encoding_dim_loop:
    for (int n = 0; n < n_neurons; n += UF1) {
        #pragma HLS LOOP_TRIPCOUNT min=NEURONS_CAPACITY/UF1 max=NEURONS_CAPACITY/UF1
        #pragma HLS PIPELINE II=1
    encoding_unroll:
        for (int u = 0; u < UF1; ++u) {
            #pragma HLS UNROLL
            int n_idx = n + u;
            if (n_idx < n_neurons) {
                int enc_idx = d * NEURONS_CAPACITY + n_idx; 
                J_input[n_idx] += encoders[enc_idx] * l;
            }
        }
    }
}

// bias_loop:
// for (int n = 0; n < n_neurons; ++n) {
//     #pragma HLS PIPELINE II=1
//     #pragma HLS LOOP_TRIPCOUNT min=MAX_DIM max=MAX_DIM
//     J_input[n] += bias[n];
// }

// hls::axis<float, 0, 0, 0> J_data;
// J_data.keep = 0b1111;
// J_data.strb = 0b0000;
// J_data.last = 0;

// // debug_stream_out_write_loop:
// for (int i = 0; i < n_neurons; i++){
//     // #pragma HLS LOOP_TRIPCOUNT min=1 max=MAX_DIM
//     #pragma HLS PIPELINE II=1

//     if (i == n_neurons - 1){
//         J_data.last   = 1;   
//     }
//     J_data.data = J_input[i];
//     J_stream.write(J_data);
// }

lif_layer_loop:
for (int neuron_id = 0; neuron_id < n_neurons; neuron_id++) {
    #pragma HLS LOOP_TRIPCOUNT min=1 max=NEURONS_CAPACITY
    #pragma HLS PIPELINE 

    float rt0 = refractory_time[neuron_id];
    float v0  = previous_voltage[neuron_id];
    float J   = J_input[neuron_id];

    float rt_sub = rt0 - dt; 
    float rt = rt_sub;

    float delta_tt = dt - rt;
    
    if (delta_tt < 0.0f)       delta_tt = 0.0f;
    else if (delta_tt > dt)   delta_tt = dt;

    float tmp = -delta_tt * inv_tau_rc;

    float lif2 = hls::expm1f(tmp);
    // float lif2 = expm1_step[neuron_id];
            
    // hls::axis<float, 0, 0, 0> tmp_data;
    // tmp_data.data = lif2;
    // tmp_data.keep = -1;
    // tmp_data.strb = 0;
    // tmp_data.last = (neuron_id == n_neurons - 1) ? 1 : 0; 
    // tmp_stream.write(tmp_data);
    
    float dv = (J - v0) * lif2;

    float v  = v0 - dv;
    float s = 0.0f;
    
    // float logterm_debug = -1.0f;
    
    if (v > 1.0f) {
        s = inv_dt;
        float frac    = -((v - 1.0f) / (J - 1.0f));
        float logterm = hls::log1pf(frac);
        // float logterm = log1p_step[neuron_id];
        // logterm_debug = logterm;
        float t_spike = dt + tau_rc * logterm;

        if (v < min_voltage) v = min_voltage;
        v  = 0.0f;
        rt = tau_ref + t_spike;
    } else {
        if (v < min_voltage) v = min_voltage;
    }
    previous_voltage[neuron_id] = v;
    refractory_time[neuron_id]  = rt;
    spike[neuron_id]            = s;
}


decoding_neuron_loop:
for (int n = 0; n < n_neurons; n++) {
    #pragma HLS LOOP_TRIPCOUNT min=NEURONS_CAPACITY max=NEURONS_CAPACITY

    float s = spike[n];

decoding_dim_loop:
    for (int d = 0; d < dim; d += UF2) {
        #pragma HLS LOOP_TRIPCOUNT min=MAX_DIM/UF2 max=MAX_DIM/UF2
        #pragma HLS PIPELINE II=1
    decoding_unroll:
        for (int u = 0; u < UF2; ++u) {
            #pragma HLS UNROLL
            int dim_idx = d + u;
            if (dim_idx < dim) {
                int dec_idx = n * MAX_DIM + dim_idx;
                decoded_out[dim_idx] += decoders[dec_idx] * s;
                // decoded_out[dim_idx] = fmaf(decoders[dec_idx], s, decoded_out[d]);

            }
        }
    }
}

#if ENABLE_PES
if (pes_learn){
    pes_pre_flit_loop:
    if (pre_synapse > 0){
        for (int i = 0; i < n_neurons; i++) {
        #pragma HLS LOOP_TRIPCOUNT min=NEURONS_CAPACITY max=NEURONS_CAPACITY
        #pragma HLS PIPELINE II=1        
        float s = spike[i];
        float filt_c = pes_pre_sig[i];
        float filt_n = pes_filt_alpha_a * filt_c + pes_filt_alpha_b * s;
        pes_pre_sig[i] = filt_n;
        }
    } else {
        for (int i = 0; i < n_neurons; i++) {
        #pragma HLS LOOP_TRIPCOUNT min=NEURONS_CAPACITY max=NEURONS_CAPACITY
        #pragma HLS PIPELINE II=1        
        pes_pre_sig[i] = spike[i];
        }
    }    
            

    error_stream_loop: for (int i = 0; i < dim; i++){
        #pragma HLS LOOP_TRIPCOUNT min = MAX_DIM max = MAX_DIM
        #pragma HLS PIPELINE II=1
        local_error[i] = error_vec[i];
        if (i == dim - 1){
            break;     
        }
    }

    for (int n = 0; n < n_neurons; n++) {
            #pragma HLS LOOP_TRIPCOUNT min=1 max=NEURONS_CAPACITY
            for (int d = 0; d < dim; d++) {
                #pragma HLS LOOP_TRIPCOUNT min=MAX_DIM max=MAX_DIM
                #pragma HLS PIPELINE II=1
                int src_idx = d * n_neurons + n;
                int dst_idx = n * MAX_DIM + d;
                decoders_addr[src_idx] = decoders[dst_idx];
                }
            }

            
    pes_update_loop_neuron:
    for (int i = 0; i < n_neurons; i++) {
        #pragma HLS LOOP_TRIPCOUNT min=NEURONS_CAPACITY max=NEURONS_CAPACITY

        float a_i = pes_pre_sig[i] * pes_alpha;

    pes_update_loop_dim:
        for (int j = 0; j < dim; j += UF_PES) {
            #pragma HLS LOOP_TRIPCOUNT min=MAX_DIM/UF_PES max=MAX_DIM/UF_PES
            #pragma HLS PIPELINE II=1

        pes_update_unroll:
            for (int u = 0; u < UF_PES; u++) {
                #pragma HLS UNROLL
                int dj = j + u;
                if (dj >= dim) continue;

                int idx = i * MAX_DIM + dj;
                decoders[idx] += local_error[dj] * a_i;
            }
        }
    }
}
#endif

if (feedback) {
    if (!pes_learn && !fb_transform) {
        same_decoders_fb:
        for (int d = 0; d < dim; d++) {
            #pragma HLS LOOP_TRIPCOUNT min=MAX_DIM max=MAX_DIM
            #pragma HLS PIPELINE II=1
            decoded_fb_out[d] = decoded_out[d];
        } 
    } else {
        decoding_feedback:
        for (int n = 0; n < n_neurons; n++) {
            #pragma HLS LOOP_TRIPCOUNT min=NEURONS_CAPACITY max=NEURONS_CAPACITY

            float s = spike[n];

        decoding_feedback_dim_loop:
            for (int d = 0; d < dim; d += UF2) {
                #pragma HLS LOOP_TRIPCOUNT min=MAX_DIM/UF2 max=MAX_DIM/UF2
                #pragma HLS PIPELINE II=1
            decoding_feedback_unroll:
                for (int u = 0; u < UF2; ++u) {
                    #pragma HLS UNROLL
                    int dim_idx = d + u;
                    if (dim_idx < dim) {
                        int dec_idx = n * MAX_DIM + dim_idx; // neuron-major layout
                        decoded_fb_out[dim_idx] += decoders_fb[dec_idx] * s;
                    }
                }
            }
        }    
    }
    if (tau_fb > 0) {
        filtering_fb: 
        for (int i=0; i < dim; i++) {
            #pragma HLS PIPELINE II=1
            #pragma HLS LOOP_TRIPCOUNT min=MAX_DIM  max=MAX_DIM
            float d = decoded_fb_out[i];
            float filt_c = local_fb[i];    
            float filt_n = fb_filt_alpha_a * filt_c + fb_filt_alpha_b * d;
            local_fb[i] = filt_n;

        } 
    } else {
        for (int i=0; i < dim; i++) {
            #pragma HLS PIPELINE II=1
            #pragma HLS LOOP_TRIPCOUNT min=MAX_DIM  max=MAX_DIM    
            local_fb[i] = decoded_fb_out[i];  
        } 
    }
}
        
out_write_loop:
for (int neuron_id = 0; neuron_id < n_neurons; neuron_id++){
    #pragma HLS LOOP_TRIPCOUNT min=1 max=NEURONS_CAPACITY
    #pragma HLS PIPELINE II=1
    spikes_out[neuron_id]  = spike[neuron_id];
    voltage_out[neuron_id] = previous_voltage[neuron_id];
}

decoded_out_write_loop:
for (int i = 0; i < dim; i++){
    #pragma HLS LOOP_TRIPCOUNT min=1 max=MAX_DIM
    #pragma HLS PIPELINE II=1
    decoded_vec[i] = decoded_out[i];
}

// This copies the state BEFORE this step's update (the update comes right after, at the end of the
// function). That is Nengo's one-timestep synapse delay, so this is the value to compare with Nengo.
filtered_out_write_loop:
for (int i = 0; i < dim; i++) {
    #pragma HLS LOOP_TRIPCOUNT min=1 max=MAX_DIM
    #pragma HLS PIPELINE II=1
    filtered_vec[i] = (tau_synapse > 0) ? filtered[i] : decoded_out[i];
}


if (tau_synapse > 0) {
    filtering_output: 
    for (int i=0; i < dim; i++){
        #pragma HLS LOOP_TRIPCOUNT min=MAX_DIM  max=MAX_DIM
        float filt = filtered[i];
        float prev_dec = decoded_out[i];              
        filtered[i] =  filt + filt_alpha * (prev_dec-filt);
    }
}
}
