package com.textoal.app;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Future;

/**
 * Sifirdan yazilmis karakter tabanli Transformer sinir agi (mini GPT).
 * Hazir kutuphane ve hazir model yoktur: ileri yayilim, geri yayilim
 * ve AdamW optimizasyonu bu dosyadadir.
 */
public final class Brain {
    static final int END = 0, ASK = 1, ANS = 2, SPECIAL = 3;
    private static final int MAGIC = 0x54584F31;

    /** Bir agirlik matrisi ve Adam durumu. */
    static final class P {
        final int id, rows, cols;
        final float[] w, m, v;
        P(int id, int rows, int cols) {
            this.id = id;
            this.rows = rows;
            this.cols = cols;
            w = new float[rows * cols];
            m = new float[rows * cols];
            v = new float[rows * cols];
        }
    }

    private static final class Layer {
        P g1, b1, wq, wk, wv, wo, g2, b2, w1, c1, w2, c2;
    }

    final int dim, heads, nLayers, ctx, hidden;
    final String chars;
    long step;
    final List<P> params = new ArrayList<P>();
    private final P tok, pos, gf, bf, out;
    private final Layer[] layers;

    public Brain(String chars, int dim, int heads, int nLayers, int ctx, long seed) {
        this.chars = chars;
        this.dim = dim;
        this.heads = heads;
        this.nLayers = nLayers;
        this.ctx = ctx;
        this.hidden = dim * 4;
        Random r = new Random(seed);
        int vocab = chars.length() + SPECIAL;
        tok = add(vocab, dim, r, 0.08f);
        pos = add(ctx, dim, r, 0.08f);
        layers = new Layer[nLayers];
        float s = (float) (1.0 / Math.sqrt(dim));
        float so = s / (float) Math.sqrt(2.0 * nLayers);
        for (int i = 0; i < nLayers; i++) {
            Layer l = new Layer();
            l.g1 = ones(dim);
            l.b1 = add(1, dim, r, 0);
            l.wq = add(dim, dim, r, s);
            l.wk = add(dim, dim, r, s);
            l.wv = add(dim, dim, r, s);
            l.wo = add(dim, dim, r, so);
            l.g2 = ones(dim);
            l.b2 = add(1, dim, r, 0);
            l.w1 = add(dim, hidden, r, s);
            l.c1 = add(1, hidden, r, 0);
            l.w2 = add(hidden, dim, r, so * 0.5f);
            l.c2 = add(1, dim, r, 0);
            layers[i] = l;
        }
        gf = ones(dim);
        bf = add(1, dim, r, 0);
        out = add(dim, vocab, r, s * 0.5f);
    }

    private P add(int rows, int cols, Random r, float std) {
        P p = new P(params.size(), rows, cols);
        if (std > 0) {
            for (int i = 0; i < p.w.length; i++) p.w[i] = (float) r.nextGaussian() * std;
        }
        params.add(p);
        return p;
    }

    private P ones(int n) {
        P p = add(1, n, null, 0);
        for (int i = 0; i < n; i++) p.w[i] = 1f;
        return p;
    }

    int vocab() {
        return chars.length() + SPECIAL;
    }

    long weightCount() {
        long n = 0;
        for (P p : params) n += p.w.length;
        return n;
    }

    boolean knows(String s) {
        for (int i = 0; i < s.length(); i++) {
            if (chars.indexOf(s.charAt(i)) < 0) return false;
        }
        return true;
    }

    /** [SORU] soru [CEVAP] cevap [SON] dizisi. Bilinmeyen harfler atlanir. */
    int[] encode(String q, String a) {
        int[] tmp = new int[q.length() + (a == null ? 0 : a.length()) + 3];
        int n = 0;
        tmp[n++] = ASK;
        for (int i = 0; i < q.length(); i++) {
            int c = chars.indexOf(q.charAt(i));
            if (c >= 0) tmp[n++] = c + SPECIAL;
        }
        tmp[n++] = ANS;
        if (a != null) {
            for (int i = 0; i < a.length(); i++) {
                int c = chars.indexOf(a.charAt(i));
                if (c >= 0) tmp[n++] = c + SPECIAL;
            }
            tmp[n++] = END;
        }
        int[] r = new int[n];
        System.arraycopy(tmp, 0, r, 0, n);
        return r;
    }

    // ---------------------------------------------------------------- matematik

    /** out += A(n x k) * W(k x m) */
    private static void mul(float[] a, float[] w, float[] o, int n, int k, int m) {
        for (int i = 0; i < n; i++) {
            int oi = i * m;
            for (int x = 0; x < k; x++) {
                float av = a[i * k + x];
                if (av == 0f) continue;
                int wi = x * m;
                for (int j = 0; j < m; j++) o[oi + j] += av * w[wi + j];
            }
        }
    }

    /** mul isleminin geri yayilimi: gW += A' * dO,  dA += dO * W' */
    private static void mulBack(float[] a, float[] w, float[] dO, float[] dA, float[] gW,
                                int n, int k, int m) {
        for (int i = 0; i < n; i++) {
            int oi = i * m;
            for (int x = 0; x < k; x++) {
                float av = a[i * k + x];
                int wi = x * m;
                float sum = 0f;
                for (int j = 0; j < m; j++) {
                    float d = dO[oi + j];
                    sum += d * w[wi + j];
                    gW[wi + j] += av * d;
                }
                dA[i * k + x] += sum;
            }
        }
    }

    /** LayerNorm. xh ve rs geri yayilim icin saklanir. */
    private static void norm(float[] x, P g, P b, float[] y, float[] xh, float[] rs, int n, int d) {
        for (int i = 0; i < n; i++) {
            int o = i * d;
            float mean = 0f;
            for (int j = 0; j < d; j++) mean += x[o + j];
            mean /= d;
            float var = 0f;
            for (int j = 0; j < d; j++) {
                float t = x[o + j] - mean;
                var += t * t;
            }
            float r = (float) (1.0 / Math.sqrt(var / d + 1e-5));
            rs[i] = r;
            for (int j = 0; j < d; j++) {
                float h = (x[o + j] - mean) * r;
                xh[o + j] = h;
                y[o + j] = h * g.w[j] + b.w[j];
            }
        }
    }

    private static void normBack(float[] dy, P g, P b, float[][] grad, float[] xh, float[] rs,
                                 float[] dx, int n, int d) {
        float[] gg = grad[g.id], gb = grad[b.id];
        for (int i = 0; i < n; i++) {
            int o = i * d;
            float m1 = 0f, m2 = 0f;
            for (int j = 0; j < d; j++) {
                float v = dy[o + j];
                gg[j] += v * xh[o + j];
                gb[j] += v;
                float t = v * g.w[j];
                m1 += t;
                m2 += t * xh[o + j];
            }
            m1 /= d;
            m2 /= d;
            for (int j = 0; j < d; j++) {
                dx[o + j] += rs[i] * (dy[o + j] * g.w[j] - m1 - xh[o + j] * m2);
            }
        }
    }

    private static final class LayerCache {
        float[] a, xh1, rs1, q, k, v, att, z, b, xh2, rs2, h, x1;
    }

    private static final class Pass {
        int n;
        float[] yIn, y, xhf, rsf, logits;
        LayerCache[] c;
    }

    // ---------------------------------------------------------------- ileri yayilim

    private Pass forward(int[] ids, int from, int n) {
        int d = dim, dh = d / heads;
        float[] x = new float[n * d];
        for (int i = 0; i < n; i++) {
            int t = ids[from + i];
            for (int j = 0; j < d; j++) x[i * d + j] = tok.w[t * d + j] + pos.w[i * d + j];
        }
        Pass p = new Pass();
        p.n = n;
        p.c = new LayerCache[nLayers];
        float scale = (float) (1.0 / Math.sqrt(dh));
        for (int li = 0; li < nLayers; li++) {
            Layer l = layers[li];
            LayerCache c = p.c[li] = new LayerCache();
            c.a = new float[n * d];
            c.xh1 = new float[n * d];
            c.rs1 = new float[n];
            norm(x, l.g1, l.b1, c.a, c.xh1, c.rs1, n, d);
            c.q = new float[n * d];
            c.k = new float[n * d];
            c.v = new float[n * d];
            mul(c.a, l.wq.w, c.q, n, d, d);
            mul(c.a, l.wk.w, c.k, n, d, d);
            mul(c.a, l.wv.w, c.v, n, d, d);
            c.att = new float[heads * n * n];
            c.z = new float[n * d];
            for (int h = 0; h < heads; h++) {
                int ho = h * dh;
                for (int i = 0; i < n; i++) {
                    int row = (h * n + i) * n;
                    float max = -Float.MAX_VALUE;
                    for (int j = 0; j <= i; j++) {
                        float s = 0f;
                        for (int e = 0; e < dh; e++) s += c.q[i * d + ho + e] * c.k[j * d + ho + e];
                        s *= scale;
                        c.att[row + j] = s;
                        if (s > max) max = s;
                    }
                    float sum = 0f;
                    for (int j = 0; j <= i; j++) {
                        float e = (float) Math.exp(c.att[row + j] - max);
                        c.att[row + j] = e;
                        sum += e;
                    }
                    for (int j = 0; j <= i; j++) {
                        float w = c.att[row + j] / sum;
                        c.att[row + j] = w;
                        for (int e = 0; e < dh; e++) c.z[i * d + ho + e] += w * c.v[j * d + ho + e];
                    }
                }
            }
            c.x1 = x.clone();
            mul(c.z, l.wo.w, c.x1, n, d, d);
            c.b = new float[n * d];
            c.xh2 = new float[n * d];
            c.rs2 = new float[n];
            norm(c.x1, l.g2, l.b2, c.b, c.xh2, c.rs2, n, d);
            c.h = new float[n * hidden];
            for (int i = 0; i < n; i++) System.arraycopy(l.c1.w, 0, c.h, i * hidden, hidden);
            mul(c.b, l.w1.w, c.h, n, d, hidden);
            for (int i = 0; i < c.h.length; i++) if (c.h[i] < 0f) c.h[i] = 0f;
            float[] x2 = c.x1.clone();
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < d; j++) x2[i * d + j] += l.c2.w[j];
            }
            mul(c.h, l.w2.w, x2, n, hidden, d);
            x = x2;
        }
        p.yIn = x;
        p.y = new float[n * d];
        p.xhf = new float[n * d];
        p.rsf = new float[n];
        norm(x, gf, bf, p.y, p.xhf, p.rsf, n, d);
        p.logits = new float[n * vocab()];
        mul(p.y, out.w, p.logits, n, d, vocab());
        return p;
    }

    // ---------------------------------------------------------------- geri yayilim

    /** targets[i] < 0 olan konumlar kayba katilmaz. Kaybi (toplam) dondurur. */
    float backward(int[] seq, float[][] grad, int[] counted) {
        int n = Math.min(seq.length - 1, ctx);
        Pass p = forward(seq, 0, n);
        int d = dim, dh = d / heads, vs = vocab();
        float[] dl = new float[n * vs];
        float loss = 0f;
        boolean answer = false;
        for (int i = 0; i < n; i++) {
            if (seq[i] == ANS) answer = true;
            if (!answer) continue;
            int target = seq[i + 1];
            int o = i * vs;
            float max = -Float.MAX_VALUE;
            for (int j = 0; j < vs; j++) if (p.logits[o + j] > max) max = p.logits[o + j];
            double sum = 0;
            for (int j = 0; j < vs; j++) {
                float e = (float) Math.exp(p.logits[o + j] - max);
                dl[o + j] = e;
                sum += e;
            }
            for (int j = 0; j < vs; j++) dl[o + j] /= (float) sum;
            loss -= (float) Math.log(Math.max(dl[o + target], 1e-9f));
            dl[o + target] -= 1f;
            counted[0]++;
        }
        float[] dy = new float[n * d];
        mulBack(p.y, out.w, dl, dy, grad[out.id], n, d, vs);
        float[] dx = new float[n * d];
        normBack(dy, gf, bf, grad, p.xhf, p.rsf, dx, n, d);

        float scale = (float) (1.0 / Math.sqrt(dh));
        for (int li = nLayers - 1; li >= 0; li--) {
            Layer l = layers[li];
            LayerCache c = p.c[li];
            // ileri beslemeli ag (MLP)
            float[] dhid = new float[n * hidden];
            mulBack(c.h, l.w2.w, dx, dhid, grad[l.w2.id], n, hidden, d);
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < d; j++) grad[l.c2.id][j] += dx[i * d + j];
            }
            for (int i = 0; i < dhid.length; i++) if (c.h[i] <= 0f) dhid[i] = 0f;
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < hidden; j++) grad[l.c1.id][j] += dhid[i * hidden + j];
            }
            float[] db = new float[n * d];
            mulBack(c.b, l.w1.w, dhid, db, grad[l.w1.id], n, d, hidden);
            float[] dx1 = dx.clone();
            normBack(db, l.g2, l.b2, grad, c.xh2, c.rs2, dx1, n, d);
            // dikkat (self-attention)
            float[] dz = new float[n * d];
            mulBack(c.z, l.wo.w, dx1, dz, grad[l.wo.id], n, d, d);
            float[] dq = new float[n * d], dk = new float[n * d], dv = new float[n * d];
            float[] ds = new float[n];
            for (int h = 0; h < heads; h++) {
                int ho = h * dh;
                for (int i = 0; i < n; i++) {
                    int row = (h * n + i) * n;
                    float mean = 0f;
                    for (int j = 0; j <= i; j++) {
                        float w = c.att[row + j];
                        float s = 0f;
                        for (int e = 0; e < dh; e++) {
                            s += dz[i * d + ho + e] * c.v[j * d + ho + e];
                            dv[j * d + ho + e] += w * dz[i * d + ho + e];
                        }
                        ds[j] = s;
                        mean += w * s;
                    }
                    for (int j = 0; j <= i; j++) {
                        float g = c.att[row + j] * (ds[j] - mean) * scale;
                        for (int e = 0; e < dh; e++) {
                            dq[i * d + ho + e] += g * c.k[j * d + ho + e];
                            dk[j * d + ho + e] += g * c.q[i * d + ho + e];
                        }
                    }
                }
            }
            float[] da = new float[n * d];
            mulBack(c.a, l.wq.w, dq, da, grad[l.wq.id], n, d, d);
            mulBack(c.a, l.wk.w, dk, da, grad[l.wk.id], n, d, d);
            mulBack(c.a, l.wv.w, dv, da, grad[l.wv.id], n, d, d);
            float[] dx0 = dx1.clone();
            normBack(da, l.g1, l.b1, grad, c.xh1, c.rs1, dx0, n, d);
            dx = dx0;
        }
        for (int i = 0; i < n; i++) {
            int t = seq[i];
            for (int j = 0; j < d; j++) {
                grad[tok.id][t * d + j] += dx[i * d + j];
                grad[pos.id][i * d + j] += dx[i * d + j];
            }
        }
        return loss;
    }

    float[][] newGrad() {
        float[][] g = new float[params.size()][];
        for (P p : params) g[p.id] = new float[p.w.length];
        return g;
    }

    // ---------------------------------------------------------------- egitim

    /** Is parcacigi basina ayrilan gradyan alanlari. */
    static final class Trainer {
        final Brain brain;
        final ExecutorService pool;
        final int workers;
        private final float[][][] grads;

        Trainer(Brain b, ExecutorService pool, int workers) {
            this.brain = b;
            this.pool = pool;
            this.workers = workers;
            grads = new float[workers][][];
            for (int i = 0; i < workers; i++) grads[i] = b.newGrad();
        }

        /** Bir egitim adimi: paralel geri yayilim + AdamW. Ortalama kaybi dondurur. */
        float step(final List<int[]> batch, float lr)
                throws InterruptedException, ExecutionException {
            List<Callable<float[]>> jobs = new ArrayList<Callable<float[]>>();
            for (int w = 0; w < workers; w++) {
                final int id = w;
                jobs.add(new Callable<float[]>() {
                    public float[] call() {
                        for (float[] g : grads[id]) java.util.Arrays.fill(g, 0f);
                        int[] count = new int[1];
                        float loss = 0f;
                        for (int i = id; i < batch.size(); i += workers) {
                            loss += brain.backward(batch.get(i), grads[id], count);
                        }
                        return new float[]{loss, count[0]};
                    }
                });
            }
            float loss = 0f, count = 0f;
            for (Future<float[]> f : pool.invokeAll(jobs)) {
                loss += f.get()[0];
                count += f.get()[1];
            }
            if (count == 0) return 0f;
            brain.apply(grads, count, lr);
            return loss / count;
        }
    }

    private void apply(float[][][] grads, float count, float lr) {
        double norm = 0;
        for (P p : params) {
            float[] g = grads[0][p.id];
            for (int w = 1; w < grads.length; w++) {
                float[] o = grads[w][p.id];
                for (int i = 0; i < g.length; i++) g[i] += o[i];
            }
            for (int i = 0; i < g.length; i++) {
                g[i] /= count;
                norm += g[i] * g[i];
            }
        }
        norm = Math.sqrt(norm);
        if (Double.isNaN(norm) || Double.isInfinite(norm)) {
            throw new ArithmeticException("Gradyan bozuldu (NaN). Modeli sifirlayin.");
        }
        float clip = norm > 1.0 ? (float) (1.0 / norm) : 1f;
        step++;
        float b1 = 0.9f, b2 = 0.99f;
        float c1 = (float) (1 - Math.pow(b1, step)), c2 = (float) (1 - Math.pow(b2, step));
        float rate = lr * Math.min(1f, step / 50f);
        for (P p : params) {
            float[] g = grads[0][p.id];
            float decay = p.rows > 1 ? 0.01f : 0f;
            for (int i = 0; i < p.w.length; i++) {
                float gr = g[i] * clip;
                p.m[i] = b1 * p.m[i] + (1 - b1) * gr;
                p.v[i] = b2 * p.v[i] + (1 - b2) * gr * gr;
                float up = (p.m[i] / c1) / ((float) Math.sqrt(p.v[i] / c2) + 1e-8f);
                p.w[i] -= rate * (up + decay * p.w[i]);
            }
        }
    }

    // ---------------------------------------------------------------- cevap uretme

    /** temperature = 0 ise en olasi harf secilir. */
    String reply(String question, float temperature, Random rnd) {
        int[] prompt = encode(question, null);
        int[] seq = new int[ctx + 1];
        int len = Math.min(prompt.length, ctx - 1);
        System.arraycopy(prompt, 0, seq, 0, len);
        seq[len - 1] = ANS;
        StringBuilder sb = new StringBuilder();
        int vs = vocab();
        while (len <= ctx) {
            Pass p = forward(seq, 0, len);
            int o = (len - 1) * vs;
            int best = END;
            for (int j = 0; j < vs; j++) {
                if (j == ASK || j == ANS) continue;
                if (p.logits[o + j] > p.logits[o + best]) best = j;
            }
            if (temperature > 0f) {
                double[] pr = new double[vs];
                double sum = 0;
                for (int j = 0; j < vs; j++) {
                    if (j == ASK || j == ANS) continue;
                    pr[j] = Math.exp((p.logits[o + j] - p.logits[o + best]) / temperature);
                    sum += pr[j];
                }
                double x = rnd.nextDouble() * sum;
                for (int j = 0; j < vs; j++) {
                    x -= pr[j];
                    if (x <= 0 && pr[j] > 0) {
                        best = j;
                        break;
                    }
                }
            }
            if (best == END) break;
            sb.append(chars.charAt(best - SPECIAL));
            seq[len++] = best;
        }
        return sb.toString();
    }

    // ---------------------------------------------------------------- kaydet / yukle

    void save(File file) throws IOException {
        File tmp = new File(file.getPath() + ".tmp");
        FileOutputStream fos = new FileOutputStream(tmp);
        DataOutputStream o = new DataOutputStream(new BufferedOutputStream(fos, 1 << 16));
        try {
            o.writeInt(MAGIC);
            o.writeInt(dim);
            o.writeInt(heads);
            o.writeInt(nLayers);
            o.writeInt(ctx);
            o.writeInt(chars.length());
            o.writeChars(chars);
            o.writeLong(step);
            for (P p : params) {
                for (float f : p.w) o.writeFloat(f);
                for (float f : p.m) o.writeFloat(f);
                for (float f : p.v) o.writeFloat(f);
            }
            o.flush();
            fos.getFD().sync();
        } finally {
            o.close();
        }
        if (!tmp.renameTo(file)) throw new IOException("Model kaydedilemedi");
    }

    static Brain load(File file) throws IOException {
        DataInputStream in = new DataInputStream(
                new BufferedInputStream(new FileInputStream(file), 1 << 16));
        try {
            if (in.readInt() != MAGIC) throw new IOException("Gecersiz model dosyasi");
            int dim = in.readInt(), heads = in.readInt(), layers = in.readInt(), ctx = in.readInt();
            int len = in.readInt();
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < len; i++) sb.append(in.readChar());
            Brain b = new Brain(sb.toString(), dim, heads, layers, ctx, 1);
            b.step = in.readLong();
            for (P p : b.params) {
                for (int i = 0; i < p.w.length; i++) p.w[i] = in.readFloat();
                for (int i = 0; i < p.m.length; i++) p.m[i] = in.readFloat();
                for (int i = 0; i < p.v.length; i++) p.v[i] = in.readFloat();
            }
            return b;
        } finally {
            in.close();
        }
    }
}
