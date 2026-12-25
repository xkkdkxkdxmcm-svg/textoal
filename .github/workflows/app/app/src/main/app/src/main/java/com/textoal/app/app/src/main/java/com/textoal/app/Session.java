package com.textoal.app;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.Charset;
import java.nio.charset.CodingErrorAction;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.locks.ReentrantLock;

/** Veri, model ve egitim durumu. Ekran kapanip acilsa da uygulama yasadikca korunur. */
public final class Session {
    static final int MAX_LEN = 128;
    static final int[] LAYERS = {1, 2, 3, 4};           // secilebilen katman sayilari
    static final int[] DIMS = {64, 96, 128, 256};       // katman basina noron = boyut x 4
    static final String BASE_CHARS =
            " abcçdefgğhıijklmnoöpqrsştuüvwxyzâîûABCÇDEFGĞHIİJKLMNOÖPQRSŞTUÜVWXYZ"
            + "0123456789.,?!:;'\"()-+*/=%&@#_";

    static final String SAMPLE =
            "merhaba | Merhaba! Nasılsın?\n"
            + "selam | Selam, hoş geldin!\n"
            + "nasılsın | İyiyim, teşekkür ederim. Sen nasılsın?\n"
            + "iyiyim | Buna sevindim!\n"
            + "adın ne | Benim adım Textoal.\n"
            + "sen kimsin | Telefonunda eğitilen küçük bir yapay zekayım.\n"
            + "ne yapıyorsun | Seninle sohbet ediyorum.\n"
            + "kaç yaşındasın | Daha yeni eğitildim.\n"
            + "günaydın | Günaydın! Güzel bir gün olsun.\n"
            + "iyi geceler | İyi geceler, tatlı rüyalar.\n"
            + "teşekkür ederim | Rica ederim.\n"
            + "görüşürüz | Görüşmek üzere, kendine iyi bak.\n"
            + "türkiyenin başkenti neresi | Ankara.\n"
            + "en sevdiğin renk ne | Mavi.\n"
            + "beni seviyor musun | Seninle konuşmayı seviyorum.\n"
            + "canım sıkılıyor | Biraz sohbet edelim o zaman.\n";

    static final class Pair {
        final String q, a;
        Pair(String q, String a) {
            this.q = q;
            this.a = a;
        }
    }

    private static Session instance;

    static synchronized Session get(File dir) {
        if (instance == null) instance = new Session(dir);
        return instance;
    }

    private final File modelFile, dataFile;
    private final ReentrantLock lock = new ReentrantLock(true);
    private final Random rnd = new Random();
    private volatile Brain brain;
    private volatile List<Pair> pairs = new ArrayList<Pair>();
    private volatile Thread worker;
    private volatile boolean stop, saveNow;
    volatile float loss = -1f, speed = 0f;
    volatile String message = "Önce veri yükleyin veya 'Örnek veri'ye basın.";

    private Session(File dir) {
        modelFile = new File(dir, "model.bin");
        dataFile = new File(dir, "data.txt");
        try {
            if (dataFile.exists()) {
                pairs = parse(decode(readAll(new FileInputStream(dataFile), 4 << 20)));
                message = pairs.size() + " soru-cevap hazır.";
            }
            if (modelFile.exists()) {
                brain = Brain.load(modelFile);
                message = "Kayıtlı model yüklendi (" + brain.step + " adım).";
            }
        } catch (Exception e) {
            message = "Kayıt okunamadı: " + e.getMessage();
        }
    }

    // ---------------------------------------------------------------- veri

    static byte[] readAll(InputStream in, int limit) throws IOException {
        try {
            byte[] buf = new byte[8192];
            java.io.ByteArrayOutputStream o = new java.io.ByteArrayOutputStream();
            int n;
            while ((n = in.read(buf)) > 0) {
                o.write(buf, 0, n);
                if (o.size() > limit) throw new IOException("Dosya çok büyük (en fazla 4 MB)");
            }
            return o.toByteArray();
        } finally {
            in.close();
        }
    }

    /** UTF-8; degilse Windows Turkce (1254) olarak okur. */
    static String decode(byte[] bytes) {
        String s;
        try {
            s = Charset.forName("UTF-8").newDecoder()
                    .onMalformedInput(CodingErrorAction.REPORT)
                    .decode(ByteBuffer.wrap(bytes)).toString();
        } catch (CharacterCodingException e) {
            s = new String(bytes, Charset.forName("windows-1254"));
        }
        return s.startsWith("\uFEFF") ? s.substring(1) : s;
    }

    static String normalizeQuestion(String s) {
        return s.toLowerCase(new Locale("tr", "TR"))
                .replaceAll("[.,!?;:]+", " ")
                .replaceAll("\\s+", " ").trim();
    }

    /**
     * Bicim 1: her satir "soru | cevap" (veya araya TAB).
     * Bicim 2: hic ayirac yoksa satirlar sirayla soru, cevap, soru, cevap...
     */
    static List<Pair> parse(String text) {
        List<String> lines = new ArrayList<String>();
        boolean separated = false;
        for (String line : text.split("\r\n|\n|\r")) {
            String t = line.trim();
            if (t.length() == 0) continue;
            lines.add(t);
            if (t.indexOf('|') >= 0 || t.indexOf('\t') >= 0) separated = true;
        }
        List<Pair> result = new ArrayList<Pair>();
        for (int i = 0; i < lines.size(); i++) {
            String q, a;
            if (separated) {
                String line = lines.get(i);
                int cut = line.indexOf('|');
                if (cut < 0) cut = line.indexOf('\t');
                if (cut < 0) continue;
                q = line.substring(0, cut);
                a = line.substring(cut + 1);
            } else {
                if (i + 1 >= lines.size()) break;
                q = lines.get(i);
                a = lines.get(++i);
            }
            q = normalizeQuestion(q);
            a = a.replaceAll("\\s+", " ").trim();
            if (q.length() == 0 || a.length() == 0) continue;
            if (q.length() + a.length() + 2 > MAX_LEN) continue; // cok uzun satir atlanir
            result.add(new Pair(q, a));
        }
        return result;
    }

    String loadData(byte[] bytes) throws IOException {
        if (training()) return "Önce eğitimi durdurun.";
        String text = decode(bytes);
        List<Pair> list = parse(text);
        if (list.isEmpty()) {
            return "Uygun satır bulunamadı. Biçim: soru | cevap (toplam en fazla "
                    + (MAX_LEN - 2) + " karakter).";
        }
        FileOutputStream o = new FileOutputStream(dataFile);
        try {
            o.write(text.getBytes("UTF-8"));
        } finally {
            o.close();
        }
        pairs = list;
        String note = "";
        lock.lock();
        try {
            if (brain != null && !knowsAll(brain, list)) {
                brain = null;
                loss = -1f;
                modelFile.delete();
                note = " Yeni semboller olduğu için model sıfırlandı.";
            }
        } finally {
            lock.unlock();
        }
        return list.size() + " soru-cevap yüklendi." + note;
    }

    private static boolean knowsAll(Brain b, List<Pair> list) {
        for (Pair p : list) if (!b.knows(p.q) || !b.knows(p.a)) return false;
        return true;
    }

    private static String vocabulary(List<Pair> list) {
        StringBuilder sb = new StringBuilder(BASE_CHARS);
        for (Pair p : list) {
            String s = p.q + p.a;
            for (int i = 0; i < s.length(); i++) {
                if (sb.indexOf(String.valueOf(s.charAt(i))) < 0) sb.append(s.charAt(i));
            }
        }
        return sb.toString();
    }

    // ---------------------------------------------------------------- egitim

    boolean training() {
        Thread t = worker;
        return t != null && t.isAlive();
    }

    /** Kayitli modelin {katman, boyut} ayari; model yoksa null. */
    int[] config() {
        Brain b = brain;
        return b == null ? null : new int[]{b.nLayers, b.dim};
    }

    /** Secilen ayarla modelin kac agirligi olacagi (Brain ile ayni hesap). */
    long estimate(int layers, int dim) {
        long vocab = vocabulary(pairs).length() + Brain.SPECIAL;
        return 2 * vocab * dim + (long) MAX_LEN * dim + 2 * dim
                + layers * (12L * dim * dim + 9L * dim);
    }

    synchronized void startTraining(final int layers, final int dim) {
        if (training()) return;
        final List<Pair> data = pairs;
        if (data.isEmpty()) {
            message = "Önce veri yükleyin.";
            return;
        }
        stop = false;
        message = "Eğitim başlıyor...";
        worker = new Thread(new Runnable() {
            public void run() {
                train(data, layers, dim);
            }
        }, "egitim");
        worker.start();
    }

    void stopTraining() {
        stop = true;
    }

    void requestSave() {
        saveNow = true;
    }

    private void train(List<Pair> data, int layers, int dim) {
        int threads = Math.max(1, Math.min(4, Runtime.getRuntime().availableProcessors() - 1));
        ExecutorService pool = Executors.newFixedThreadPool(threads);
        try {
            lock.lock();
            try {
                if (brain == null) {
                    int heads = dim > 128 ? 8 : 4;
                    brain = new Brain(vocabulary(data), dim, heads, layers, MAX_LEN,
                            System.nanoTime());
                }
            } finally {
                lock.unlock();
            }
            Brain b = brain;
            Brain.Trainer trainer = new Brain.Trainer(b, pool, threads);
            List<int[]> all = new ArrayList<int[]>();
            for (Pair p : data) all.add(b.encode(p.q, p.a));
            List<int[]> queue = new ArrayList<int[]>();
            long lastSave = System.currentTimeMillis();
            while (!stop) {
                List<int[]> batch = new ArrayList<int[]>();
                while (batch.size() < 16) {
                    if (queue.isEmpty()) {
                        queue.addAll(all);
                        Collections.shuffle(queue, rnd);
                    }
                    batch.add(queue.remove(queue.size() - 1));
                }
                long t0 = System.nanoTime();
                float l;
                lock.lock();
                try {
                    // buyuk modelde hizli ogrenme takilmaya yol aciyor
                    l = trainer.step(batch, b.dim > 100 ? 0.001f : 0.004f);
                } finally {
                    lock.unlock();
                }
                float sec = (System.nanoTime() - t0) / 1e9f;
                loss = loss < 0 ? l : loss * 0.95f + l * 0.05f;
                speed = 1f / Math.max(sec, 1e-4f);
                message = loss < 0.02f
                        ? "Model iyi öğrendi. Durdurup sohbet edebilirsiniz."
                        : "Eğitiliyor... kayıp 0.02'nin altına inene kadar bekleyin.";
                if (saveNow || System.currentTimeMillis() - lastSave > 30000) {
                    saveNow = false;
                    save();
                    lastSave = System.currentTimeMillis();
                }
            }
            save();
            message = "Eğitim durdu, model kaydedildi.";
        } catch (Throwable e) {
            message = "Eğitim hatası: " + e;
        } finally {
            pool.shutdown();
        }
    }

    private void save() throws IOException {
        lock.lock();
        try {
            if (brain != null) brain.save(modelFile);
        } finally {
            lock.unlock();
        }
    }

    // ---------------------------------------------------------------- sohbet

    String reply(String text, boolean creative) {
        lock.lock();
        try {
            if (brain == null) return "Henüz model yok. Veri yükleyip 'Eğit'e basın.";
            String q = normalizeQuestion(text);
            if (q.length() > MAX_LEN - 20) q = q.substring(0, MAX_LEN - 20);
            String a = brain.reply(q, creative ? 0.7f : 0f, rnd);
            return a.length() == 0 ? "..." : a;
        } finally {
            lock.unlock();
        }
    }

    /** En fazla 30 soruyu modele sorar, verideki cevapla birebir karsilastirir. */
    String exam() {
        List<Pair> data = new ArrayList<Pair>(pairs);
        if (brain == null || data.isEmpty()) return "Sınav için veri ve eğitilmiş model gerekli.";
        Collections.shuffle(data, rnd);
        int total = Math.min(30, data.size()), right = 0;
        for (int i = 0; i < total; i++) {
            Pair p = data.get(i);
            // ayni sorunun birden fazla cevabi varsa hepsi dogru sayilir
            String got = reply(p.q, false);
            for (Pair o : pairs) {
                if (o.q.equals(p.q) && o.a.equals(got)) {
                    right++;
                    break;
                }
            }
        }
        return "Sınav sonucu: " + total + " sorudan " + right + " tanesi birebir doğru.";
    }

    synchronized void reset() {
        if (training()) {
            message = "Önce eğitimi durdurun.";
            return;
        }
        lock.lock();
        try {
            brain = null;
            loss = -1f;
            speed = 0f;
            modelFile.delete();
            message = "Model silindi. Sıfırdan eğitebilirsiniz.";
        } finally {
            lock.unlock();
        }
    }

    String status() {
        Brain b = brain;
        StringBuilder sb = new StringBuilder();
        sb.append("Veri: ").append(pairs.size()).append(" çift");
        if (b != null) {
            sb.append("  •  Ağırlık: ").append(b.weightCount())
              .append("\nAdım: ").append(b.step);
            if (loss >= 0) sb.append(String.format(Locale.US, "  •  Kayıp: %.3f", loss));
            if (training()) sb.append(String.format(Locale.US, "  •  %.1f adım/sn", speed));
        }
        sb.append('\n').append(message);
        return sb.toString();
    }
}
