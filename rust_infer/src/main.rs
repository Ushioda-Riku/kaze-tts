use mimalloc::MiMalloc;
use ort::{
    environment::Environment,
    session::{builder::GraphOptimizationLevel, Session},
    value::TensorRef,
};
use realfft::{ComplexToReal, RealFftPlanner};
use rustfft::num_complex::Complex32;
use std::env;
use std::f32::consts::PI;
use std::sync::Arc;
use std::time::Instant;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

const SAMPLE_RATE: usize = 24_000;
const N_FFT: usize = 1024;
const HOP_SIZE: usize = 240;
const N_BINS: usize = N_FFT / 2 + 1; // 513

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn configure_realtime_thread_win11(logical_core: usize) {
    use std::arch::x86_64::{_mm_getcsr, _mm_setcsr};
    unsafe {
        _mm_setcsr(_mm_getcsr() | 0x8040); // FTZ | DAZ
        extern "system" {
            fn GetCurrentThread() -> *mut core::ffi::c_void;
            fn SetThreadAffinityMask(h_thread: *mut core::ffi::c_void, mask: usize) -> usize;
        }
        SetThreadAffinityMask(GetCurrentThread(), 1usize << logical_core);
    }
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
fn configure_realtime_thread_win11(_logical_core: usize) {}

fn create_session(env: &Environment, path: &str) -> ort::Result<Session> {
    Session::builder(env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(1)?
        .with_inter_threads(1)?
        .with_parallel_execution(false)?
        .with_intra_op_spinning(false)?
        .with_inter_op_spinning(false)?
        .with_memory_pattern(true)?
        .commit_from_file(path)
}

struct StreamingIstft {
    n_fft: usize,
    hop: usize,
    irfft: Arc<dyn ComplexToReal<f32>>,
    win: Vec<f32>,
    win_sq: Vec<f32>,
    spec_buf: Vec<Complex32>,
    time_buf: Vec<f32>,
    scratch: Vec<Complex32>,
    ola_buf: Vec<f32>,
    env_buf: Vec<f32>,
}

impl StreamingIstft {
    fn new(n_fft: usize, hop: usize) -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let irfft = planner.plan_fft_inverse(n_fft);
        let scratch = irfft.make_scratch_vec();
        let win: Vec<f32> = (0..n_fft)
            .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / n_fft as f32).cos()))
            .collect();
        let win_sq: Vec<f32> = win.iter().map(|&w| w * w).collect();
        Self {
            n_fft,
            hop,
            irfft,
            win,
            win_sq,
            spec_buf: vec![Complex32::new(0.0, 0.0); n_fft / 2 + 1],
            time_buf: vec![0.0; n_fft],
            scratch,
            ola_buf: vec![0.0; n_fft],
            env_buf: vec![0.0; n_fft],
        }
    }

    fn reset(&mut self) {
        self.ola_buf.fill(0.0);
        self.env_buf.fill(0.0);
    }

    fn synthesize_all(&mut self, re: &[f32], im: &[f32], n_frames: usize, pcm_out: &mut Vec<f32>) {
        self.reset();
        pcm_out.clear();
        pcm_out.reserve(n_frames * self.hop);
        let inv_n = 1.0 / (self.n_fft as f32);
        for t in 0..n_frames {
            for k in 0..N_BINS {
                let idx = k * n_frames + t;
                self.spec_buf[k] = Complex32::new(re[idx], im[idx]);
            }
            self.spec_buf[0].im = 0.0;
            self.spec_buf[N_BINS - 1].im = 0.0;
            self.irfft
                .process_with_scratch(&mut self.spec_buf, &mut self.time_buf, &mut self.scratch)
                .expect("irfft failed");
            for i in 0..self.n_fft {
                self.ola_buf[i] += self.time_buf[i] * inv_n * self.win[i];
                self.env_buf[i] += self.win_sq[i];
            }
            for i in 0..self.hop {
                pcm_out.push(self.ola_buf[i] / self.env_buf[i].max(1e-8));
            }
            self.ola_buf.copy_within(self.hop..self.n_fft, 0);
            self.ola_buf[self.n_fft - self.hop..].fill(0.0);
            self.env_buf.copy_within(self.hop..self.n_fft, 0);
            self.env_buf[self.n_fft - self.hop..].fill(0.0);
        }
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn main() -> ort::Result<()> {
    configure_realtime_thread_win11(0);
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage: kaze_rust_infer <enc.onnx> <dec.onnx> <voc.onnx> [iters=50]");
        std::process::exit(1);
    }
    let iters: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(50);

    let env = ort::init().build()?;
    let mut enc = create_session(&env, &args[1])?;
    let mut dec = create_session(&env, &args[2])?;
    let mut voc = create_session(&env, &args[3])?;
    let mut istft = StreamingIstft::new(N_FFT, HOP_SIZE);

    // Representative Japanese utterance (~3.0s, 48 phoneme+prosody tokens)
    let ph_ids: Vec<i64> = vec![
        2, 21, 9, 8, 49, 12, 36, 13, 6, 9, 7, 34, 9, 36, 9, 51, 9, 6,
        10, 7, 10, 12, 8, 31, 12, 6, 47, 13, 8, 13, 34, 9, 48, 13, 36, 12, 3,
    ];
    let style_id: Vec<i64> = vec![0];
    let mut pcm_all = Vec::with_capacity(SAMPLE_RATE * 5);

    let mut run_once = |enc: &mut Session, dec: &mut Session, voc: &mut Session| -> ort::Result<(f64, f64, f64, f64)> {
        let t0 = Instant::now();
        let ph_t = TensorRef::from_array_view(([1usize, ph_ids.len()], ph_ids.as_slice()))?;
        let st_t = TensorRef::from_array_view(([1usize], style_id.as_slice()))?;
        let enc_out = enc.run(ort::inputs!["phoneme_ids" => ph_t, "style_id" => st_t])?;
        let (h_shape, h_data) = enc_out[0].try_extract_tensor::<f32>()?;
        let (_, log_dur) = enc_out[1].try_extract_tensor::<f32>()?;

        let c_dim = h_shape[1] as usize;
        let l_dim = h_shape[2] as usize;
        let mut durs = vec![0usize; l_dim];
        let mut total_t = 0usize;
        for i in 0..l_dim {
            let pid = ph_ids[i];
            if matches!(pid, 2 | 3 | 4 | 6 | 7 | 8) {
                durs[i] = 0;
            } else {
                let d = (log_dur[i].exp() - 1.0).round().max(1.0) as usize;
                durs[i] = d;
                total_t += d;
            }
        }
        let t_orig = total_t.max(1);
        let total_t = if t_orig % 2 == 1 { t_orig + 1 } else { t_orig };

        let mut h_exp = vec![0.0f32; c_dim * total_t];
        let mut ph_exp = vec![0i64; total_t];
        let mut rel_pos = vec![0.0f32; total_t];
        let mut log_dur_f = vec![0.0f32; total_t];
        let mut b_prox = vec![0.0f32; total_t];

        let mut cur = 0usize;
        for i in 0..l_dim {
            let d = durs[i];
            if d == 0 { continue; }
            let ld = ((d as f32) + 1.0).ln();
            for step in 0..d {
                let u = if d == 1 { 0.5 } else { step as f32 / (d - 1) as f32 };
                let t = cur + step;
                ph_exp[t] = ph_ids[i];
                rel_pos[t] = u;
                log_dur_f[t] = ld;
                b_prox[t] = 1.0 - (PI * u).sin();
            }
            for c in 0..c_dim {
                let val = h_data[c * l_dim + i];
                h_exp[c * total_t + cur .. c * total_t + cur + d].fill(val);
            }
            cur += d;
        }
        if total_t > t_orig && t_orig > 0 {
            let last = t_orig - 1;
            ph_exp[last + 1] = ph_exp[last];
            rel_pos[last + 1] = rel_pos[last];
            log_dur_f[last + 1] = log_dur_f[last];
            b_prox[last + 1] = b_prox[last];
            for c in 0..c_dim {
                h_exp[c * total_t + last + 1] = h_exp[c * total_t + last];
            }
        }

        let dec_out = dec.run(ort::inputs![
            "h_exp" => TensorRef::from_array_view(([1usize, c_dim, total_t], h_exp.as_slice()))?,
            "ph_exp" => TensorRef::from_array_view(([1usize, total_t], ph_exp.as_slice()))?,
            "rel_pos" => TensorRef::from_array_view(([1usize, total_t], rel_pos.as_slice()))?,
            "log_dur_f" => TensorRef::from_array_view(([1usize, total_t], log_dur_f.as_slice()))?,
            "b_prox" => TensorRef::from_array_view(([1usize, 1, total_t], b_prox.as_slice()))?,
        ])?;
        let (_, log_mel) = dec_out[0].try_extract_tensor::<f32>()?;
        let (_, f0_hz) = dec_out[1].try_extract_tensor::<f32>()?;
        let (_, vuv_prob) = dec_out[2].try_extract_tensor::<f32>()?;
        let t_ac = t0.elapsed().as_secs_f64() * 1000.0;

        // Fast deterministic Xorshift32 zero-mean unit-variance excitation noise
        let mut rng_state: u32 = 0x9E37_79B9;
        let mut next_unit = || -> f32 {
            let mut s = 0.0f32;
            for _ in 0..3 {
                rng_state ^= rng_state << 13;
                rng_state ^= rng_state >> 17;
                rng_state ^= rng_state << 5;
                s += (rng_state as f32) * (1.0 / 4294967296.0) - 0.5;
            }
            s * 2.0 // approx N(0, 1) via Irwin-Hall(3)
        };
        let n_elems = N_BINS * total_t;
        let mut nre = vec![0.0f32; n_elems];
        let mut nim = vec![0.0f32; n_elems];
        for i in 0..n_elems {
            nre[i] = next_unit();
            nim[i] = next_unit();
        }
        let voc_out = voc.run(ort::inputs![
            "log_mel" => TensorRef::from_array_view(([1usize, 80, total_t], log_mel))?,
            "f0" => TensorRef::from_array_view(([1usize, 1, total_t], f0_hz))?,
            "vuv" => TensorRef::from_array_view(([1usize, 1, total_t], vuv_prob))?,
            "noise_re" => TensorRef::from_array_view(([1usize, N_BINS, total_t], nre.as_slice()))?,
            "noise_im" => TensorRef::from_array_view(([1usize, N_BINS, total_t], nim.as_slice()))?,
        ])?;
        let (_, spec_re) = voc_out[0].try_extract_tensor::<f32>()?;
        let (_, spec_im) = voc_out[1].try_extract_tensor::<f32>()?;
        let t_voc = t0.elapsed().as_secs_f64() * 1000.0 - t_ac;

        istft.synthesize_all(spec_re, spec_im, total_t, &mut pcm_all);
        pcm_all.truncate(t_orig * HOP_SIZE);
        let t_tot = t0.elapsed().as_secs_f64() * 1000.0;
        let audio_sec = pcm_all.len() as f64 / SAMPLE_RATE as f64;
        Ok((t_ac, t_voc, t_tot, audio_sec))
    };

    for _ in 0..10 {
        let _ = run_once(&mut enc, &mut dec, &mut voc)?;
    }

    let mut rtfs = Vec::with_capacity(iters);
    let mut acs = Vec::with_capacity(iters);
    let mut vocs = Vec::with_capacity(iters);
    let mut tots = Vec::with_capacity(iters);
    let mut last_sec = 0.0;
    for _ in 0..iters {
        let (a, v, tot, sec) = run_once(&mut enc, &mut dec, &mut voc)?;
        acs.push(a);
        vocs.push(v);
        tots.push(tot);
        rtfs.push((tot / 1000.0) / sec.max(1e-6));
        last_sec = sec;
    }
    rtfs.sort_by(|a, b| a.total_cmp(b));
    acs.sort_by(|a, b| a.total_cmp(b));
    vocs.sort_by(|a, b| a.total_cmp(b));
    tots.sort_by(|a, b| a.total_cmp(b));

    println!(
        "{{\"iters\":{},\"audio_sec\":{:.3},\"acoustic_p50_ms\":{:.3},\"vocoder_p50_ms\":{:.3},\"total_p50_ms\":{:.3},\"rtf_p50\":{:.5},\"rtf_p95\":{:.5},\"speedup_x\":{:.1}}}",
        iters, last_sec,
        percentile(&acs, 0.50),
        percentile(&vocs, 0.50),
        percentile(&tots, 0.50),
        percentile(&rtfs, 0.50),
        percentile(&rtfs, 0.95),
        1.0 / percentile(&rtfs, 0.50)
    );
    Ok(())
}
