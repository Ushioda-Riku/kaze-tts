use realfft::{ComplexToReal, RealFftPlanner};
use rustfft::num_complex::Complex32;
use std::f32::consts::PI;
use std::sync::Arc;
use std::time::Instant;

pub struct StreamingIstft {
    n_fft: usize,
    hop: usize,
    irfft: Arc<dyn ComplexToReal<f32>>,
    win: Vec<f32>,
    win_sq: Vec<f32>,
    spec_buf: Vec<Complex32>,
    time_buf: Vec<f32>,
    scratch: Vec<Complex32>,
}

impl StreamingIstft {
    pub fn new(n_fft: usize, hop: usize) -> Self {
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
        }
    }

    pub fn istft_batch(&mut self, spec_re: &[f32], spec_im: &[f32], t_frames: usize) -> Vec<f32> {
        let n_bins = self.n_fft / 2 + 1;
        let out_len = (t_frames - 1) * self.hop + self.n_fft;
        let mut y = vec![0.0f32; out_len];
        let mut env = vec![0.0f32; out_len];
        let inv_n = 1.0 / (self.n_fft as f32);

        for t in 0..t_frames {
            for k in 0..n_bins {
                let idx = k * t_frames + t;
                self.spec_buf[k] = Complex32::new(spec_re[idx], spec_im[idx]);
            }
            self.spec_buf[0].im = 0.0;
            self.spec_buf[n_bins - 1].im = 0.0;

            self.irfft
                .process_with_scratch(&mut self.spec_buf, &mut self.time_buf, &mut self.scratch)
                .unwrap();

            let s = t * self.hop;
            for i in 0..self.n_fft {
                y[s + i] += self.time_buf[i] * inv_n * self.win[i];
                env[s + i] += self.win_sq[i];
            }
        }
        for i in 0..out_len {
            if env[i] > 1e-8 {
                y[i] /= env[i];
            }
        }
        let pad = self.n_fft / 2;
        y[pad..(pad + t_frames * self.hop).min(out_len)].to_vec()
    }
}

fn main() {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    unsafe {
        use std::arch::x86_64::{_mm_getcsr, _mm_setcsr};
        _mm_setcsr(_mm_getcsr() | 0x8040); // FTZ + DAZ
    }

    let n_fft = 1024;
    let hop = 240;
    let t_frames = 100; // 1.0 second of 24kHz audio
    let n_bins = n_fft / 2 + 1;
    let mut istft = StreamingIstft::new(n_fft, hop);
    let spec_re = vec![0.1f32; n_bins * t_frames];
    let spec_im = vec![0.0f32; n_bins * t_frames];

    // Warmup
    for _ in 0..10 {
        let _ = istft.istft_batch(&spec_re, &spec_im, t_frames);
    }
    let t0 = Instant::now();
    let iters = 200;
    for _ in 0..iters {
        let _ = istft.istft_batch(&spec_re, &spec_im, t_frames);
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
    println!("Rust SIMD iSTFT (1.0s @ 24kHz): {:.4} ms/utt (RTF={:.6})", elapsed_ms, elapsed_ms / 1000.0);
}
