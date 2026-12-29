mod v2_flash;

use bytemuck::{Pod, Zeroable};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;
use wgpu::util::DeviceExt;

const SHADER_SRC: &str = include_str!("../../shaders/wgsl/phase_attn_kv.wgsl");
const SHADER_QWEN4_SRC: &str = include_str!("../../shaders/wgsl/phase_attn_qwen4_hd256.wgsl");

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Params {
    num_tokens: u32,
    num_heads: u32,
    head_dim: u32,
    pad0: u32,
}

fn canonical_json(v: &Value) -> String {
    match v {
        Value::Null => "null".to_string(),
        Value::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => serde_json::to_string(s).unwrap(),
        Value::Array(arr) => {
            let parts: Vec<String> = arr.iter().map(canonical_json).collect();
            format!("[{}]", parts.join(","))
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().filter(|k| k.as_str() != "receipt_sha256").collect();
            keys.sort();
            let parts: Vec<String> = keys
                .iter()
                .map(|k| format!("{}:{}", serde_json::to_string(k).unwrap(), canonical_json(&map[*k])))
                .collect();
            format!("{{{}}}", parts.join(","))
        }
    }
}

fn receipt_sha256(v: &Value) -> String {
    let mut hasher = Sha256::new();
    hasher.update(canonical_json(v).as_bytes());
    format!("{:x}", hasher.finalize())
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007FFFFF;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7C00;
    }
    sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
}

fn pack_f16_pair(a: f32, b: f32) -> u32 {
    (f32_to_f16_bits(a) as u32) | ((f32_to_f16_bits(b) as u32) << 16)
}

fn build_e8_codebook_flat() -> Vec<f32> {
    // 16 inner cross-polytope (r_in=1.143) + 240 E8 Gosset kissing vectors (r_out=2.422) = 256 x 8 = 2048 f32
    let mut out = Vec::with_capacity(256 * 8);
    let r_in = 1.143_f32;
    let r_out = 2.422_f32;
    for i in 0..8 {
        for s in [-1.0_f32, 1.0_f32] {
            for k in 0..8 {
                out.push(if k == i { s * r_in } else { 0.0 });
            }
        }
    }
    let s2 = r_out / 2.0_f32.sqrt();
    for i in 0..8 {
        for j in (i + 1)..8 {
            for s1 in [-1.0_f32, 1.0_f32] {
                for s2_sign in [-1.0_f32, 1.0_f32] {
                    for k in 0..8 {
                        if k == i {
                            out.push(s1 * s2);
                        } else if k == j {
                            out.push(s2_sign * s2);
                        } else {
                            out.push(0.0);
                        }
                    }
                }
            }
        }
    }
    let s8 = r_out / 8.0_f32.sqrt();
    for mask in 0u32..256u32 {
        if mask.count_ones() % 2 == 0 {
            for b in 0..8 {
                let sign = if ((mask >> (7 - b)) & 1) == 1 { -1.0_f32 } else { 1.0_f32 };
                out.push(sign * s8);
            }
        }
    }
    assert_eq!(out.len(), 256 * 8);
    out
}

fn build_vq4d_256_codebook_flat() -> Vec<f32> {
    // Deterministic Lloyd-optimized 256 x 4 spherical Gaussian codebook (zero model data!)
    let mut state: u64 = 0x5EED_2026_0401;
    let mut next_u = || -> f32 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((state >> 40) as f32 + 0.5) / ((1u32 << 24) as f32)).clamp(1e-6, 1.0 - 1e-6)
    };
    let n_samples = 8192usize;
    let mut xs = Vec::with_capacity(n_samples * 4);
    for _ in 0..(n_samples * 2) {
        let u1 = next_u();
        let u2 = next_u();
        let r = (-2.0_f32 * u1.ln()).sqrt();
        let theta = 2.0_f32 * std::f32::consts::PI * u2;
        xs.push(r * theta.cos());
        xs.push(r * theta.sin());
    }
    let mut cb = xs[0..(256 * 4)].to_vec();
    for _ in 0..8 {
        let mut sums = vec![0.0_f32; 256 * 4];
        let mut cnts = vec![0u32; 256];
        let n2: Vec<f32> = (0..256).map(|ci| {
            let b = ci * 4;
            cb[b]*cb[b] + cb[b+1]*cb[b+1] + cb[b+2]*cb[b+2] + cb[b+3]*cb[b+3]
        }).collect();
        for s in 0..n_samples {
            let x = &xs[s * 4..(s + 1) * 4];
            let (mut bi, mut bs) = (0usize, -1e30_f32);
            for ci in 0..256 {
                let b = ci * 4;
                let sc = 2.0*(x[0]*cb[b] + x[1]*cb[b+1] + x[2]*cb[b+2] + x[3]*cb[b+3]) - n2[ci];
                if sc > bs { bs = sc; bi = ci; }
            }
            cnts[bi] += 1;
            for k in 0..4 { sums[bi * 4 + k] += x[k]; }
        }
        for ci in 0..256 {
            if cnts[ci] > 0 {
                let inv = 1.0_f32 / (cnts[ci] as f32);
                for k in 0..4 { cb[ci * 4 + k] = sums[ci * 4 + k] * inv; }
            }
        }
    }
    cb
}

fn run_bench(num_tokens: u32, num_heads: u32, iters: u32) -> Value {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("No WebGPU hardware adapter found");
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("phaseattn-gpu"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .expect("Failed to open WebGPU device");

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("phase_attn_kv"),
        source: wgpu::ShaderSource::Wgsl(SHADER_SRC.into()),
    });

    let params = Params {
        num_tokens,
        num_heads,
        head_dim: 128,
        pad0: 0,
    };
    let inv_freq: Vec<f32> = (0..64)
        .map(|m| 1.0_f32 / 1_000_000.0_f32.powf((2.0 * m as f32) / 128.0))
        .collect();
    let rh_signs: Vec<f32> = (0..128)
        .map(|i| if ((i * 2654435761u32) >> 31) == 0 { 1.0_f32 } else { -1.0_f32 })
        .collect();
    let mu_k: Vec<f32> = (0..(num_heads as usize * 128))
        .map(|i| ((i as f32 * 0.137).sin()) * 2.5)
        .collect();
    let w_k: Vec<f32> = vec![1.0_f32; num_heads as usize * 128];
    let cb_vq4d = build_vq4d_256_codebook_flat();
    let cb_e8 = build_e8_codebook_flat();
    let q_vec: Vec<f32> = (0..(num_heads as usize * 128))
        .map(|i| ((i as f32 * 0.311).cos()) * 0.7)
        .collect();

    let ht_total = (num_heads as usize) * (num_tokens as usize);
    let mut k_fp16_packed = Vec::with_capacity(ht_total * 64);
    for h in 0..(num_heads as usize) {
        for t in 0..(num_tokens as usize) {
            let mut k_pre = [0.0_f32; 128];
            for d in 0..128 {
                let s = (((h * 131 + t * 17 + d * 7) as f32) * 0.073).sin() * 0.65;
                k_pre[d] = mu_k[h * 128 + d] + s;
            }
            let mut k_post = [0.0_f32; 128];
            for m in 0..64 {
                let ang = (t as f32) * inv_freq[m];
                let c = ang.cos();
                let s = ang.sin();
                k_post[m] = k_pre[m] * c - k_pre[m + 64] * s;
                k_post[m + 64] = k_pre[m + 64] * c + k_pre[m] * s;
            }
            for p in 0..64 {
                k_fp16_packed.push(pack_f16_pair(k_post[2 * p], k_post[2 * p + 1]));
            }
        }
    }

    // Synthetic packed E8 buffer (16 bytes/tok) + RMS
    let k_e8_packed: Vec<u32> = (0..(ht_total * 4)).map(|i| ((i as u32).wrapping_mul(2654435761)) ^ 0xA55A1234).collect();
    let k_e8_rms: Vec<f32> = vec![0.65_f32; ht_total];

    let b_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let mk_ro = |label, data: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: data,
            usage: wgpu::BufferUsages::STORAGE,
        })
    };
    let b_inv = mk_ro("inv_freq", bytemuck::cast_slice(&inv_freq));
    let b_rh = mk_ro("rh_signs", bytemuck::cast_slice(&rh_signs));
    let b_mu = mk_ro("mu_k", bytemuck::cast_slice(&mu_k));
    let b_wk = mk_ro("w_k", bytemuck::cast_slice(&w_k));
    let b_cb4 = mk_ro("cb_vq4d", bytemuck::cast_slice(&cb_vq4d));
    let b_cbe8 = mk_ro("cb_e8", bytemuck::cast_slice(&cb_e8));
    let b_q = mk_ro("q_vec", bytemuck::cast_slice(&q_vec));
    let b_fp16 = mk_ro("k_fp16", bytemuck::cast_slice(&k_fp16_packed));
    let b_e8p = mk_ro("k_e8p", bytemuck::cast_slice(&k_e8_packed));
    let b_e8r = mk_ro("k_e8r", bytemuck::cast_slice(&k_e8_rms));

    let b_vq4p = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("k_vq4d_packed"),
        size: (ht_total * 8 * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let b_vq4r = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("k_vq4d_rms"),
        size: (ht_total * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let b_scores = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("scores"),
        size: (ht_total * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let b_readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (ht_total * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bgl0"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 5, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 6, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 7, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
        ],
    });
    let bgl1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bgl1"),
        entries: &[
            wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 5, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
        ],
    });

    let bg0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg0"),
        layout: &bgl0,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: b_params.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: b_inv.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: b_rh.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: b_mu.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: b_wk.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: b_cb4.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: b_cbe8.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: b_q.as_entire_binding() },
        ],
    });
    let bg1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg1"),
        layout: &bgl1,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: b_fp16.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: b_vq4p.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: b_vq4r.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: b_e8p.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: b_e8r.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: b_scores.as_entire_binding() },
        ],
    });

    let pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("pl"),
        bind_group_layouts: &[&bgl0, &bgl1],
        push_constant_ranges: &[],
    });
    let mk_pipe = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pl_layout),
            module: &shader,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        })
    };
    let p_pack = mk_pipe("pack_vq4d_key");
    let p_fp16 = mk_pipe("score_fp16_base");
    let p_vq4d = mk_pipe("score_vq4d_decode");
    let p_e8 = mk_pipe("score_e8_decode");

    let run_once = |pipe: &wgpu::ComputePipeline, count: u32| -> f64 {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bg0, &[]);
            pass.set_bind_group(1, &bg1, &[]);
            for _ in 0..count {
                pass.dispatch_workgroups(num_tokens, num_heads, 1);
            }
        }
        let t0 = Instant::now();
        queue.submit(Some(enc.finish()));
        device.poll(wgpu::Maintain::Wait);
        t0.elapsed().as_secs_f64() * 1000.0 / (count as f64)
    };

    let read_scores = |pipe: &wgpu::ComputePipeline| -> Vec<f32> {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bg0, &[]);
            pass.set_bind_group(1, &bg1, &[]);
            pass.dispatch_workgroups(num_tokens, num_heads, 1);
        }
        enc.copy_buffer_to_buffer(&b_scores, 0, &b_readback, 0, (ht_total * 4) as u64);
        queue.submit(Some(enc.finish()));
        let slice = b_readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            tx.send(res).unwrap();
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range();
        let vals: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        b_readback.unmap();
        vals
    };

    // Warmup + Pack once so k_vq4d_packed contains real GPU-quantized keys!
    let _ = run_once(&p_pack, 2);
    let pack_ms = run_once(&p_pack, iters.min(10));

    let s_fp16 = read_scores(&p_fp16);
    let s_vq4d = read_scores(&p_vq4d);

    // Compute exact cosine similarity & RMSE between FP16 attention logits and GPU-packed VQ4D-256 logits!
    let mut dot_ab = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    let mut mse = 0.0_f64;
    for (a, b) in s_fp16.iter().zip(s_vq4d.iter()) {
        let af = *a as f64;
        let bf = *b as f64;
        dot_ab += af * bf;
        na += af * af;
        nb += bf * bf;
        mse += (af - bf) * (af - bf);
    }
    let cos_sim = dot_ab / (na.sqrt() * nb.sqrt()).max(1e-12);
    let rmse = (mse / (ht_total as f64)).sqrt();

    // Benchmark decode attention scoring latency across FP16 vs VQ4D-256 vs E8-256
    let _ = run_once(&p_fp16, 4);
    let fp16_ms = run_once(&p_fp16, iters);
    let _ = run_once(&p_vq4d, 4);
    let vq4d_ms = run_once(&p_vq4d, iters);
    let _ = run_once(&p_e8, 4);
    let e8_ms = run_once(&p_e8, iters);

    let fp16_bytes = (ht_total * 256) as f64;
    let vq4d_bytes = (ht_total * 36) as f64;
    let e8_bytes = (ht_total * 20) as f64;

    json!({
        "adapter_name": info.name,
        "adapter_backend": format!("{:?}", info.backend),
        "num_tokens": num_tokens,
        "num_heads": num_heads,
        "head_dim": 128,
        "iterations": iters,
        "pack_vq4d_ms": (pack_ms * 1000.0).round() / 1000.0,
        "score_fp16_ms": (fp16_ms * 1000.0).round() / 1000.0,
        "score_vq4d_ms": (vq4d_ms * 1000.0).round() / 1000.0,
        "score_e8_ms": (e8_ms * 1000.0).round() / 1000.0,
        "fp16_kv_mb": ((fp16_bytes / 1_048_576.0) * 1000.0).round() / 1000.0,
        "vq4d_kv_mb": ((vq4d_bytes / 1_048_576.0) * 1000.0).round() / 1000.0,
        "e8_kv_mb": ((e8_bytes / 1_048_576.0) * 1000.0).round() / 1000.0,
        "vq4d_vram_reduction_x": ((fp16_bytes / vq4d_bytes) * 100.0).round() / 100.0,
        "e8_vram_reduction_x": ((fp16_bytes / e8_bytes) * 100.0).round() / 100.0,
        "vq4d_logit_cosine_sim": (cos_sim * 100000.0).round() / 100000.0,
        "vq4d_logit_rmse": (rmse * 100000.0).round() / 100000.0,
        "vq4d_effective_gb_s": (((fp16_bytes / 1e9) / (vq4d_ms / 1000.0)) * 100.0).round() / 100.0,
        "e8_effective_gb_s": (((fp16_bytes / 1e9) / (e8_ms / 1000.0)) * 100.0).round() / 100.0,
    })
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() >= 3 && args[1] == "verify-receipt" {
        let path = PathBuf::from(&args[2]);
        let txt = fs::read_to_string(&path).expect("Failed to read receipt");
        let val: Value = serde_json::from_str(&txt).expect("Invalid JSON");
        let claimed = val.get("receipt_sha256").and_then(|v| v.as_str()).unwrap_or("");
        let computed = receipt_sha256(&val);
        if claimed == computed && claimed.len() == 64 {
            println!("[VALID] {} sha256={}...", path.file_name().unwrap().to_string_lossy(), &computed[..16]);
            std::process::exit(0);
        } else {
            eprintln!("[INVALID] claimed={} computed={}", claimed, computed);
            std::process::exit(1);
        }
    }

    let out_path = if args.len() >= 3 && args[1] == "--out" {
        Some(PathBuf::from(&args[2]))
    } else {
        None
    };

    let b_4k = run_bench(4096, 4, 25);
    let b_16k = run_bench(16384, 4, 20);
    let b_32k = run_bench(32768, 4, 15);
    let b_128mb = run_bench(32768, 16, 10);
    let b_q4_32k = run_qwen4_hd256_bench(32768, 2, 15);
    let b_q4_128k = run_qwen4_hd256_bench(131072, 2, 10);
    let cb_vq4d = build_vq4d_256_codebook_flat();
    let cb_e8 = build_e8_codebook_flat();
    let v2_32k = v2_flash::run_v2_flash_bench(32768, 2, 128, 15, &cb_vq4d, &cb_e8);
    let v2_128k = v2_flash::run_v2_flash_bench(131072, 2, 256, 10, &cb_vq4d, &cb_e8);

    let mut receipt = json!({
        "project": "PhaseAttn",
        "version": "2.0.0",
        "receipt_type": "bare_metal_webgpu_kernel_benchmark",
        "adapter": b_16k["adapter_name"],
        "backend": b_16k["adapter_backend"],
        "benchmarks": [b_4k, b_16k, b_32k, b_128mb],
        "qwen4_partial_rope_hd256_benchmarks": [b_q4_32k, b_q4_128k],
        "phaseattn_v2_flash_vs_fp16": [v2_32k, v2_128k],
    });
    let digest = receipt_sha256(&receipt);
    receipt["receipt_sha256"] = Value::String(digest);
    let pretty = serde_json::to_string_pretty(&receipt).unwrap();
    println!("{}", pretty);

    if let Some(p) = out_path {
        if let Some(parent) = p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(&p, pretty).expect("Failed to write receipt");
    }
}

fn run_qwen4_hd256_bench(num_tokens: u32, num_heads: u32, iters: u32) -> Value {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("No WebGPU hardware adapter found");
    let info = adapter.get_info();
    let mut limits = wgpu::Limits::default();
    limits.max_storage_buffer_binding_size = adapter.limits().max_storage_buffer_binding_size;
    limits.max_buffer_size = adapter.limits().max_buffer_size;
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("phaseattn-qwen4"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .expect("Failed to open WebGPU device");

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("phase_attn_qwen4_hd256"),
        source: wgpu::ShaderSource::Wgsl(SHADER_QWEN4_SRC.into()),
    });

    let params = Params {
        num_tokens,
        num_heads,
        head_dim: 256,
        pad0: 64, // rotary_dim = 64
    };
    let inv_freq: Vec<f32> = (0..32)
        .map(|m| 1.0_f32 / 10_000_000.0_f32.powf((2.0 * m as f32) / 64.0))
        .collect();
    let rh_signs: Vec<f32> = (0..256)
        .map(|i| if ((i * 2654435761u32) >> 31) == 0 { 1.0_f32 } else { -1.0_f32 })
        .collect();
    let mu_k: Vec<f32> = (0..(num_heads as usize * 256))
        .map(|i| ((i as f32 * 0.137).sin()) * 2.5)
        .collect();
    let w_k: Vec<f32> = vec![1.0_f32; num_heads as usize * 256];
    let cb_vq4d = build_vq4d_256_codebook_flat();
    let cb_e8 = build_e8_codebook_flat();
    let q_vec: Vec<f32> = (0..(num_heads as usize * 256))
        .map(|i| ((i as f32 * 0.311).cos()) * 0.7)
        .collect();

    let ht_total = (num_heads as usize) * (num_tokens as usize);
    let mut k_fp16_packed = Vec::with_capacity(ht_total * 128);
    for h in 0..(num_heads as usize) {
        for t in 0..(num_tokens as usize) {
            let mut k_pre = [0.0_f32; 256];
            for d in 0..256 {
                let s = (((h * 131 + t * 17 + d * 7) as f32) * 0.073).sin() * 0.65;
                k_pre[d] = mu_k[h * 256 + d] + s;
            }
            let mut k_post = k_pre;
            for m in 0..32 {
                let ang = (t as f32) * inv_freq[m];
                let c = ang.cos();
                let s = ang.sin();
                k_post[m] = k_pre[m] * c - k_pre[m + 32] * s;
                k_post[m + 32] = k_pre[m + 32] * c + k_pre[m] * s;
            }
            for p in 0..128 {
                k_fp16_packed.push(pack_f16_pair(k_post[2 * p], k_post[2 * p + 1]));
            }
        }
    }

    let k_e8_packed: Vec<u32> = (0..(ht_total * 8)).map(|i| ((i as u32).wrapping_mul(2654435761)) ^ 0xA55A1234).collect();
    let k_e8_rms: Vec<f32> = vec![0.65_f32; ht_total];

    let b_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let mk_ro = |label, data: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: data,
            usage: wgpu::BufferUsages::STORAGE,
        })
    };
    let b_inv = mk_ro("inv_freq", bytemuck::cast_slice(&inv_freq));
    let b_rh = mk_ro("rh_signs", bytemuck::cast_slice(&rh_signs));
    let b_mu = mk_ro("mu_k", bytemuck::cast_slice(&mu_k));
    let b_wk = mk_ro("w_k", bytemuck::cast_slice(&w_k));
    let b_cb4 = mk_ro("cb_vq4d", bytemuck::cast_slice(&cb_vq4d));
    let b_cbe8 = mk_ro("cb_e8", bytemuck::cast_slice(&cb_e8));
    let b_q = mk_ro("q_vec", bytemuck::cast_slice(&q_vec));
    let b_fp16 = mk_ro("k_fp16", bytemuck::cast_slice(&k_fp16_packed));
    let b_e8p = mk_ro("k_e8p", bytemuck::cast_slice(&k_e8_packed));
    let b_e8r = mk_ro("k_e8r", bytemuck::cast_slice(&k_e8_rms));

    let b_vq4p = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("k_vq4d_packed"),
        size: (ht_total * 16 * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let b_vq4r = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("k_vq4d_rms"),
        size: (ht_total * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let b_scores = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("scores"),
        size: (ht_total * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let b_readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (ht_total * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let ro_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let rw_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("q4_bgl0"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            ro_entry(1), ro_entry(2), ro_entry(3), ro_entry(4), ro_entry(5), ro_entry(6), ro_entry(7),
        ],
    });
    let bgl1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("q4_bgl1"),
        entries: &[ro_entry(0), rw_entry(1), rw_entry(2), ro_entry(3), ro_entry(4), rw_entry(5)],
    });
    let bg0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("q4_bg0"),
        layout: &bgl0,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: b_params.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: b_inv.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: b_rh.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: b_mu.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: b_wk.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: b_cb4.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: b_cbe8.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: b_q.as_entire_binding() },
        ],
    });
    let bg1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("q4_bg1"),
        layout: &bgl1,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: b_fp16.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: b_vq4p.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: b_vq4r.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: b_e8p.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: b_e8r.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: b_scores.as_entire_binding() },
        ],
    });
    let pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("q4_pl"),
        bind_group_layouts: &[&bgl0, &bgl1],
        push_constant_ranges: &[],
    });
    let mk_pipe = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pl_layout),
            module: &shader,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        })
    };
    let p_pack = mk_pipe("pack_qwen4_vq4d");
    let p_fp16 = mk_pipe("score_qwen4_fp16");
    let p_vq4d = mk_pipe("score_qwen4_vq4d");
    let p_e8 = mk_pipe("score_qwen4_e8");

    // WebGPU max_compute_workgroups_per_dimension = 65535 -> split tok across (wg.x, wg.z) cleanly!
    let wg_x = num_tokens.min(65535);
    let wg_z = (num_tokens + 65534) / 65535;

    let run_once = |pipe: &wgpu::ComputePipeline, count: u32| -> f64 {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bg0, &[]);
            pass.set_bind_group(1, &bg1, &[]);
            for _ in 0..count {
                pass.dispatch_workgroups(wg_x, num_heads, wg_z);
            }
        }
        let t0 = Instant::now();
        queue.submit(Some(enc.finish()));
        device.poll(wgpu::Maintain::Wait);
        t0.elapsed().as_secs_f64() * 1000.0 / (count as f64)
    };

    let read_scores = |pipe: &wgpu::ComputePipeline| -> Vec<f32> {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bg0, &[]);
            pass.set_bind_group(1, &bg1, &[]);
            pass.dispatch_workgroups(wg_x, num_heads, wg_z);
        }
        enc.copy_buffer_to_buffer(&b_scores, 0, &b_readback, 0, (ht_total * 4) as u64);
        queue.submit(Some(enc.finish()));
        let slice = b_readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            tx.send(res).unwrap();
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range();
        let vals: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        b_readback.unmap();
        vals
    };

    let _ = run_once(&p_pack, 2);
    let pack_ms = run_once(&p_pack, iters.min(6));
    let s_fp16 = read_scores(&p_fp16);
    let s_vq4d = read_scores(&p_vq4d);

    let (mut dot_ab, mut na, mut nb, mut mse) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for (a, b) in s_fp16.iter().zip(s_vq4d.iter()) {
        let (af, bf) = (*a as f64, *b as f64);
        dot_ab += af * bf; na += af * af; nb += bf * bf;
        mse += (af - bf) * (af - bf);
    }
    let cos_sim = dot_ab / (na.sqrt() * nb.sqrt()).max(1e-12);
    let rmse = (mse / (ht_total as f64)).sqrt();

    let _ = run_once(&p_fp16, 3);
    let fp16_ms = run_once(&p_fp16, iters);
    let _ = run_once(&p_vq4d, 3);
    let vq4d_ms = run_once(&p_vq4d, iters);
    let _ = run_once(&p_e8, 3);
    let e8_ms = run_once(&p_e8, iters);

    let fp16_bytes = (ht_total * 512) as f64;
    let vq4d_bytes = (ht_total * 68) as f64;
    let e8_bytes = (ht_total * 36) as f64;

    json!({
        "geometry": "Qwen4-35B-A3B Partial-RoPE (hd=256, rotary_dim=64, 10 full-attn layers)",
        "adapter_name": info.name,
        "adapter_backend": format!("{:?}", info.backend),
        "num_tokens": num_tokens,
        "num_heads": num_heads,
        "head_dim": 256,
        "rotary_dim": 64,
        "pack_vq4d_ms": (pack_ms * 1000.0).round() / 1000.0,
        "score_fp16_ms": (fp16_ms * 1000.0).round() / 1000.0,
        "score_vq4d_ms": (vq4d_ms * 1000.0).round() / 1000.0,
        "score_e8_ms": (e8_ms * 1000.0).round() / 1000.0,
        "fp16_layer_k_mb": ((fp16_bytes / 1_048_576.0) * 1000.0).round() / 1000.0,
        "vq4d_layer_k_mb": ((vq4d_bytes / 1_048_576.0) * 1000.0).round() / 1000.0,
        "e8_layer_k_mb": ((e8_bytes / 1_048_576.0) * 1000.0).round() / 1000.0,
        "vq4d_vram_reduction_x": ((fp16_bytes / vq4d_bytes) * 100.0).round() / 100.0,
        "e8_vram_reduction_x": ((fp16_bytes / e8_bytes) * 100.0).round() / 100.0,
        "vq4d_logit_cosine_sim": (cos_sim * 100000.0).round() / 100000.0,
        "vq4d_logit_rmse": (rmse * 100000.0).round() / 100000.0,
        "full_10layer_kv_fp16_gb": ((fp16_bytes * 20.0 / 1_073_741_824.0) * 1000.0).round() / 1000.0,
        "full_10layer_kv_asym_1_5b_gb": (((vq4d_bytes + e8_bytes) * 10.0 / 1_073_741_824.0) * 1000.0).round() / 1000.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gpu_pack_unpack_roundtrip_and_receipt() {
        let res = run_bench(512, 2, 3);
        let cos_sim = res["vq4d_logit_cosine_sim"].as_f64().unwrap();
        assert!(cos_sim > 0.99, "Expected GPU VQ4D-256 logit cosine similarity > 0.99, got {}", cos_sim);
        let q4 = run_qwen4_hd256_bench(512, 2, 3);
        let q4_cos = q4["vq4d_logit_cosine_sim"].as_f64().unwrap();
        assert!(q4_cos > 0.99, "Expected Qwen4 hd=256 GPU cosine similarity > 0.99, got {}", q4_cos);
        let cb4 = build_vq4d_256_codebook_flat();
        let cbe = build_e8_codebook_flat();
        let v2 = v2_flash::run_v2_flash_bench(1024, 2, 16, 3, &cb4, &cbe);
        let v2_cos = v2["attention_output_cosine_sim"].as_f64().unwrap();
        assert!(v2_cos > 0.92, "Expected PhaseAttn-Flash v2.0 (K2/V1-E8) output cosine similarity > 0.92, got {}", v2_cos);
        let mut r = json!({"project": "PhaseAttn", "cos": cos_sim, "q4_cos": q4_cos});
        let h = receipt_sha256(&r);
        r["receipt_sha256"] = Value::String(h.clone());
        assert_eq!(receipt_sha256(&r), h);
    }
}
