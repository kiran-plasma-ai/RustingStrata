//! Persistent GPU K/V cache and single-submit layer forward for Muse Glimmer (Vulkan `deepseek::mat` backend).
//! Activations, K/V and norm weights stay on GPU 0; a forward pass records its dispatches into one command buffer and
//! reads back logits once (one fence) instead of once per projection group.

use super::{MuseModel, rms_norm};
use crate::backend::{ATT_SPLITS, Backend, Buf, att_gqa_min};
use crate::cpu_worker::TMAX;
use crate::deepseek::mat::dev::Dev;
use rayon::prelude::*;

pub(crate) struct MuseGpu {
    max_ctx: usize,
    max_nt: usize,
    kc: Vec<Buf>,
    vc: Vec<Buf>,
    x: Buf, nrm: Buf, q: Buf, qn: Buf, k: Buf, kn: Buf, v: Buf, gate: Buf, att: Buf, ao: Buf, tmp: Buf,
    fnrm: Buf, fg: Buf, fu: Buf, fd: Buf, h: Buf, logits: Buf, part: Buf, step: Buf, xq: Buf,
    out_norm_w: Buf,
    cap: Option<(usize, Buf)>,
    attn_norm: Vec<Buf>, q_norm: Vec<Buf>, k_norm: Vec<Buf>, post_attn_norm: Vec<Buf>,
    ffn_norm: Vec<Buf>, post_ffw_norm: Vec<Buf>,
}

impl MuseGpu {
    pub fn new(be: &dyn Backend, m: &MuseModel, max_ctx: usize, max_nt: usize) -> Option<Self> {
        let cfg = &m.cfg;
        let (n, qw, kvw, ffn) = (cfg.n_embd, cfg.n_head * cfg.head_dim, cfg.n_head_kv * cfg.head_dim, cfg.n_ff);
        let hd = cfg.head_dim;
        let kv_w_row = be.kv_words(kvw, hd).max(1);
        let kv_v_row = be.kv_words_v(kvw, hd).max(1);
        let mut kc = Vec::with_capacity(cfg.n_layer);
        let mut vc = Vec::with_capacity(cfg.n_layer);
        for _ in 0..cfg.n_layer {
            kc.push(be.alloc(max_ctx * kv_w_row * 2).ok()?);
            vc.push(be.alloc(max_ctx * kv_v_row * 2).ok()?);
        }
        let put_w = |w: &[f32]| -> Option<Buf> {
            let b = be.alloc(4 * w.len()).ok()?;
            be.put(w, &b, 0).ok()?;
            Some(b)
        };
        // Upload weights flush once after the loop (be.sync below), so allocate and copy first.
        let mut attn_norm = Vec::new(); let mut q_norm = Vec::new(); let mut k_norm = Vec::new();
        let mut post_attn_norm = Vec::new(); let mut ffn_norm = Vec::new(); let mut post_ffw_norm = Vec::new();
        for l in &m.layers {
            attn_norm.push(put_w(&l.attn_norm)?);
            q_norm.push(put_w(&l.q_norm)?);
            k_norm.push(put_w(&l.k_norm)?);
            post_attn_norm.push(put_w(&l.post_attn_norm)?);
            ffn_norm.push(put_w(&l.ffn_norm)?);
            post_ffw_norm.push(put_w(&l.post_ffw_norm)?);
        }
        let out_norm_w = put_w(&m.out_norm)?;
        be.sync().ok()?;
        Some(Self {
            max_ctx, max_nt, kc, vc,
            x: be.alloc(4 * max_nt * n).ok()?, nrm: be.alloc(4 * max_nt * n).ok()?,
            q: be.alloc(4 * max_nt * qw).ok()?, qn: be.alloc(4 * max_nt * qw).ok()?,
            k: be.alloc(4 * max_nt * kvw).ok()?, kn: be.alloc(4 * max_nt * kvw).ok()?,
            v: be.alloc(4 * max_nt * kvw).ok()?, gate: be.alloc(4 * max_nt * qw).ok()?,
            att: be.alloc(4 * max_nt * qw).ok()?, ao: be.alloc(4 * max_nt * n).ok()?, tmp: be.alloc(4 * max_nt * n).ok()?,
            fnrm: be.alloc(4 * max_nt * n).ok()?, fg: be.alloc(4 * max_nt * ffn).ok()?, fu: be.alloc(4 * max_nt * ffn).ok()?,
            fd: be.alloc(4 * max_nt * n).ok()?, h: be.alloc(4 * max_nt * n).ok()?,
            logits: be.alloc(4 * max_nt.min(64) * cfg.n_vocab).ok()?,
            part: be.alloc(4 * max_nt.min(TMAX) * cfg.n_head * ATT_SPLITS * (hd + 2)).ok()?,
            step: be.alloc(4 * 2 * max_nt).ok()?, xq: be.alloc(2 * max_nt * n * 2).ok()?,
            out_norm_w, cap: { let sz = 4 * max_nt * 8 * n; Some((sz, be.alloc(sz).ok()?)) }, attn_norm, q_norm, k_norm, post_attn_norm, ffn_norm, post_ffw_norm,
        })
    }

    fn gemv(be: &dyn Backend, w: &crate::backend::GpuTensor, x: u64, y: u64, nt: usize, cols: usize, rows: usize) -> anyhow::Result<()> {
        if nt <= TMAX { be.gemvn(w, x, cols, y, rows, nt) } else { be.gemm_dense(w, nt, x, cols, y, rows, 0) }
    }
    fn gemv_xq(be: &dyn Backend, w: &crate::backend::GpuTensor, x: u64, xq: u64, y: u64, nt: usize, cols: usize, rows: usize) -> anyhow::Result<()> {
        if nt <= TMAX { be.gemvq(w, x, cols, xq, y, rows, nt) } else { be.gemm_dense(w, nt, x, cols, y, rows, 0) }
    }

    pub fn forward(&mut self, be: &dyn Backend, d: &Dev, m: &MuseModel, seq: &[(u32, Option<&[f32]>)], p0: usize, want_last: bool, all_logits: bool) -> Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        let cfg = &m.cfg;
        if seq.is_empty() || p0 + seq.len() > self.max_ctx || (all_logits && seq.len() > 64) { return None; }
        if seq.len() > self.max_nt {
            // Split oversized batches so each fits GPU activation buffers; only the last chunk computes logits.
            let mut all_log = Vec::new();
            let mut all_cap = Vec::new();
            let len = seq.len();
            let mut off = 0usize;
            while off < len {
                let end = (off + self.max_nt).min(len);
                let last_chunk = end == len;
                let (lg, cp) = self.forward(be, d, m, &seq[off..end], p0 + off, want_last && last_chunk, all_logits && last_chunk)?;
                if all_logits { all_log.extend(lg); } else if last_chunk { all_log = lg; }
                all_cap.extend(cp);
                off = end;
            }
            return Some((all_log, all_cap));
        }
        let nt = seq.len();
        let (n, nh, nkv, hd) = (cfg.n_embd, cfg.n_head, cfg.n_head_kv, cfg.head_dim);
        let (qw, kvw) = (nh * hd, nkv * hd);
        let eps = cfg.eps;
        let post_eps = cfg.post_eps;
        let base = cfg.rope_base;
        let cap_layers: Vec<usize> = (0..cfg.n_layer).filter(|il| m.capture_layers.contains(il)).collect();
        if !cap_layers.is_empty() {
            let need = 4 * nt * cap_layers.len() * n;
            let cur = self.cap.as_ref().map(|(sz, _)| *sz).unwrap_or(0);
            if cur < need {
                match be.alloc(need) {
                    Ok(b) => self.cap = Some((need, b)),
                    Err(e) => { eprintln!("[muse-gpu-kv] cap alloc failed: {e:#}"); return None; }
                }
            }
        }

        // Host-side embeddings (small: nt * n floats) and position array uploaded into the open command buffer.
        let mut x0 = vec![0f32; nt * n];
        let mut raw = vec![0f32; n];
        for (t, (id, emb)) in seq.iter().enumerate() {
            if let Some(e) = emb { raw.copy_from_slice(e); } else { m.embed_tok(*id, &mut raw); }
            rms_norm(&raw, eps, &mut x0[t * n..(t + 1) * n]);
        }
        let mut steps = vec![0i32; 2 * nt];
        for t in 0..nt { steps[2 * t] = (p0 + t) as i32; }
        macro_rules! gt {
            ($e:expr) => { match $e { Ok(v) => v, Err(e) => { eprintln!("[muse-gpu-kv] op failed at gpu_kv.rs:{}: {e:#}", line!()); return None; } } };
        }
        gt!(be.put(&x0, &self.x, 0));
        gt!(be.put(&steps, &self.step, 0));

        let mut cap_slot = 0usize;
        for il in 0..cfg.n_layer {
            let l = &m.layers[il];
            gt!(be.rms_norm(self.x.addr(), n, self.attn_norm[il].addr(), self.nrm.addr(), n, n, nt, eps));
            if nt <= TMAX { gt!(be.quant_xq(self.nrm.addr(), n, n, nt, self.xq.addr())); }
            gt!(Self::gemv_xq(be, d.tensor(l.wq.gpu.unwrap()), self.nrm.addr(), self.xq.addr(), self.q.addr(), nt, n, qw));
            gt!(Self::gemv_xq(be, d.tensor(l.wk.gpu.unwrap()), self.nrm.addr(), self.xq.addr(), self.k.addr(), nt, n, kvw));
            gt!(Self::gemv_xq(be, d.tensor(l.wv.gpu.unwrap()), self.nrm.addr(), self.xq.addr(), self.v.addr(), nt, n, kvw));
            gt!(Self::gemv_xq(be, d.tensor(l.wgate.gpu.unwrap()), self.nrm.addr(), self.xq.addr(), self.gate.addr(), nt, n, qw));
            gt!(be.rms_norm(self.q.addr(), hd, self.q_norm[il].addr(), self.qn.addr(), hd, hd, nh * nt, eps));
            gt!(be.rms_norm(self.k.addr(), hd, self.k_norm[il].addr(), self.kn.addr(), hd, hd, nkv * nt, eps));
            if cfg.rope[il] {
                gt!(be.rope_adjacent(self.qn.addr(), self.step.addr(), nt * nh, nh, hd, base));
                gt!(be.rope_adjacent(self.kn.addr(), self.step.addr(), nt * nkv, nkv, hd, base));
            }
            gt!(be.kv_store(self.kn.addr(), self.v.addr(), self.kc[il].addr(), self.vc[il].addr(), kvw, nt, self.step.addr(), hd));
            let win = if cfg.swa[il] { cfg.window } else { 0 };
            if nt >= 16 {
                gt!(be.attn_prefill_m(self.qn.addr(), self.kc[il].addr(), self.vc[il].addr(), 0, self.att.addr(), self.step.addr(),
                    nt, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), 0, 0, 0, win));
            } else {
                gt!(be.attn_decode_gq(self.qn.addr(), self.kc[il].addr(), self.vc[il].addr(), 0, self.att.addr(), self.part.addr(),
                    self.step.addr(), nh, nkv, hd, 1.0 / (hd as f32).sqrt(), att_gqa_min(), nt, 0, win));
            }
            gt!(be.sigmoid_mul(self.att.addr(), self.gate.addr(), nt * qw));
            gt!(Self::gemv(be, d.tensor(l.wo.gpu.unwrap()), self.att.addr(), self.ao.addr(), nt, qw, n));
            gt!(be.rms_norm(self.ao.addr(), n, self.post_attn_norm[il].addr(), self.tmp.addr(), n, n, nt, post_eps));
            gt!(be.add(self.x.addr(), self.tmp.addr(), nt * n));
            gt!(be.rms_norm(self.x.addr(), n, self.ffn_norm[il].addr(), self.fnrm.addr(), n, n, nt, eps));
            if nt <= TMAX { gt!(be.quant_xq(self.fnrm.addr(), n, n, nt, self.xq.addr())); }
            gt!(Self::gemv_xq(be, d.tensor(l.ffn_gate.gpu.unwrap()), self.fnrm.addr(), self.xq.addr(), self.fg.addr(), nt, n, cfg.n_ff));
            gt!(Self::gemv_xq(be, d.tensor(l.ffn_up.gpu.unwrap()), self.fnrm.addr(), self.xq.addr(), self.fu.addr(), nt, n, cfg.n_ff));
            gt!(be.swiglu(self.fg.addr(), self.fu.addr(), nt * cfg.n_ff));
            gt!(Self::gemv(be, d.tensor(l.ffn_down.gpu.unwrap()), self.fg.addr(), self.fd.addr(), nt, cfg.n_ff, n));
            gt!(be.rms_norm(self.fd.addr(), n, self.post_ffw_norm[il].addr(), self.tmp.addr(), n, n, nt, post_eps));
            gt!(be.add(self.x.addr(), self.tmp.addr(), nt * n));
            if m.capture_layers.contains(&il) {
                if let Some((_, cb)) = &self.cap {
                    gt!(be.dtod(&self.x, 0, cb, cap_slot * 4 * n * nt, 4 * n * nt));
                }
                cap_slot += 1;
            }
        }
        // Queue lm_head before any readback so both outputs go over PCIe in one command-buffer submit + fence.
        let log_rows = if all_logits { nt } else if want_last { 1 } else { 0 };
        if log_rows > 0 {
            let src = if all_logits { self.x.addr() } else { self.x.addr() + 4 * ((nt - 1) * n) as u64 };
            gt!(be.rms_norm(src, n, self.out_norm_w.addr(), self.h.addr(), n, n, log_rows, eps));
            gt!(Self::gemv(be, d.tensor(m.out_w.gpu.unwrap()), self.h.addr(), self.logits.addr(), log_rows, n, cfg.n_vocab));
        }
        // Pack captured layer features right after logits inside one host-visible staging area by copying them into
        // the tail of the logits buffer (allocated with max_nt vocab rows, plenty of headroom).
        let cap_bytes = cap_slot * nt * n * 4;
        let cap_off_floats = log_rows * cfg.n_vocab;
        let logits_buf_bytes = 4 * self.max_nt.min(64) * cfg.n_vocab;
        let use_tail = log_rows * cfg.n_vocab * 4 + cap_bytes <= logits_buf_bytes;
        if cap_slot > 0 && use_tail {
            if let Some((_, cb)) = &self.cap {
                gt!(be.dtod(cb, 0, &self.logits, 4 * cap_off_floats, cap_bytes));
            }
        }

        let mut logits_out = Vec::new();
        let mut captured: Vec<Vec<f32>> = Vec::new();
        if cap_slot > 0 && use_tail {
            let flat = gt!(be.get(&self.logits, 0, cap_off_floats + cap_slot * nt * n));
            let tail = &flat[cap_off_floats..];
            captured = vec![Vec::with_capacity(cap_slot * n); nt];
            for s_i in 0..cap_slot {
                for t in 0..nt { captured[t].extend_from_slice(&tail[(s_i * nt + t) * n..(s_i * nt + t + 1) * n]); }
            }
            if log_rows > 0 { logits_out = softcap_rows(flat[..cap_off_floats].to_vec(), log_rows, cfg.n_vocab, cfg.logit_scale, cfg.softcap); }
        } else {
            if log_rows > 0 {
                let raw = gt!(be.get(&self.logits, 0, log_rows * cfg.n_vocab));
                logits_out = softcap_rows(raw, log_rows, cfg.n_vocab, cfg.logit_scale, cfg.softcap);
            } else {
                gt!(be.sync());
            }
            if cap_slot > 0 {
                if let Some((_, cb)) = &self.cap {
                    let flat = gt!(be.get(cb, 0, cap_slot * nt * n));
                    captured = vec![Vec::with_capacity(cap_slot * n); nt];
                    for s_i in 0..cap_slot {
                        for t in 0..nt { captured[t].extend_from_slice(&flat[(s_i * nt + t) * n..(s_i * nt + t + 1) * n]); }
                    }
                }
            }
        }
        Some((logits_out, captured))
    }
}

fn softcap_rows(raw: Vec<f32>, rows: usize, nv: usize, scale: f32, cap: f32) -> Vec<Vec<f32>> {
    raw.par_chunks(nv).take(rows).map(|row| row.iter().map(|&x| if cap > 0.0 { cap * ((x * scale / cap).tanh()) } else { x * scale }).collect()).collect()
}

/// Construct GPU state for a model when running on the single-GPU Vulkan `deepseek::mat` backend.
pub(crate) fn open_for_model(m: &MuseModel) -> Option<MuseGpu> {
    if std::env::var("STRATA_MUSE_NO_GPU_KV").ok().as_deref() == Some("1") { return None; }
    let d = crate::deepseek::mat::dev::get()?;
    let guard = d.lock().unwrap();
    if guard.backend_count() != 1 || guard.backend0().name() != "vulkan" { return None; }
    let max_ctx = m.cfg.n_ctx.min(8192).max(4096);
    let max_nt = 128usize;
    let gpu = MuseGpu::new(guard.backend0(), m, max_ctx, max_nt)?;
    drop(guard);
    Some(gpu)
}
