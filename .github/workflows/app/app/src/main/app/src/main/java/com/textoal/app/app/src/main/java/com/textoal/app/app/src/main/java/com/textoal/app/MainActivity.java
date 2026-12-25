package com.textoal.app;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.DialogInterface;
import android.content.Intent;
import android.graphics.Color;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.text.InputType;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.view.inputmethod.EditorInfo;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Spinner;
import android.widget.TextView;
import android.widget.Toast;

public class MainActivity extends Activity {
    private static final int PICK_FILE = 1;

    private Session session;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private TextView status;
    private Button trainButton, sendButton;
    private Spinner layers, width;
    private TextView estimate;
    private CheckBox creative;
    private EditText input;
    private LinearLayout chat;
    private ScrollView scroll;

    private final Runnable refresh = new Runnable() {
        public void run() {
            status.setText(session.status());
            estimate.setText(String.format(new java.util.Locale("tr", "TR"),
                    "Seçili ayar: %,d ağırlık",
                    session.estimate(selectedLayers(), selectedDim())));
            boolean on = session.training();
            trainButton.setText(on ? "Durdur" : "Eğit");
            layers.setEnabled(!on);
            width.setEnabled(!on);
            if (on) getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
            else getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
            ui.postDelayed(this, 500);
        }
    };

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        session = Session.get(getFilesDir());

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.rgb(18, 18, 22));
        root.setPadding(dp(10), dp(10), dp(10), dp(10));

        status = new TextView(this);
        status.setTextColor(Color.LTGRAY);
        status.setTextSize(13);
        root.addView(status);

        LinearLayout row1 = row();
        row1.addView(button("Veri yükle", new View.OnClickListener() {
            public void onClick(View v) {
                pickFile();
            }
        }), weight());
        row1.addView(button("Örnek veri", new View.OnClickListener() {
            public void onClick(View v) {
                try {
                    load(Session.SAMPLE.getBytes("UTF-8"));
                } catch (java.io.UnsupportedEncodingException e) {
                    toast(e.toString());
                }
            }
        }), weight());
        root.addView(row1);

        LinearLayout settings = row();
        String[] layerNames = new String[Session.LAYERS.length];
        for (int i = 0; i < layerNames.length; i++) layerNames[i] = Session.LAYERS[i] + " katman";
        String[] widthNames = new String[Session.DIMS.length];
        for (int i = 0; i < widthNames.length; i++) widthNames[i] = Session.DIMS[i] * 4 + " nöron";
        layers = spinner(layerNames);
        width = spinner(widthNames);
        settings.addView(layers, weight());
        settings.addView(width, weight());
        root.addView(settings);
        estimate = new TextView(this);
        estimate.setTextColor(Color.LTGRAY);
        root.addView(estimate);
        showModelConfig();

        LinearLayout row2 = row();
        trainButton = button("Eğit", new View.OnClickListener() {
            public void onClick(View v) {
                if (session.training()) session.stopTraining();
                else train();
            }
        });
        row2.addView(trainButton, weight());
        row2.addView(button("Sına", new View.OnClickListener() {
            public void onClick(View v) {
                runExam();
            }
        }), weight());
        row2.addView(button("Sıfırla", new View.OnClickListener() {
            public void onClick(View v) {
                confirmReset();
            }
        }), weight());
        root.addView(row2);

        creative = new CheckBox(this);
        creative.setText("Yaratıcı cevap (rastgelelik)");
        creative.setTextColor(Color.LTGRAY);
        root.addView(creative);

        chat = new LinearLayout(this);
        chat.setOrientation(LinearLayout.VERTICAL);
        scroll = new ScrollView(this);
        scroll.addView(chat);
        root.addView(scroll, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        LinearLayout row3 = row();
        input = new EditText(this);
        input.setHint("Mesaj yazın");
        input.setTextColor(Color.WHITE);
        input.setHintTextColor(Color.GRAY);
        input.setInputType(InputType.TYPE_CLASS_TEXT);
        input.setImeOptions(EditorInfo.IME_ACTION_SEND);
        input.setOnEditorActionListener(new TextView.OnEditorActionListener() {
            public boolean onEditorAction(TextView v, int action, android.view.KeyEvent e) {
                send();
                return true;
            }
        });
        row3.addView(input, weight());
        sendButton = button("Gönder", new View.OnClickListener() {
            public void onClick(View v) {
                send();
            }
        });
        row3.addView(sendButton);
        root.addView(row3);

        setContentView(root);
    }

    @Override
    protected void onResume() {
        super.onResume();
        ui.post(refresh);
    }

    @Override
    protected void onPause() {
        super.onPause();
        ui.removeCallbacks(refresh);
        session.requestSave();
    }

    private Spinner spinner(String[] names) {
        Spinner s = new Spinner(this);
        s.setAdapter(new ArrayAdapter<String>(this,
                android.R.layout.simple_spinner_dropdown_item, names));
        return s;
    }

    private int selectedLayers() {
        return Session.LAYERS[layers.getSelectedItemPosition()];
    }

    private int selectedDim() {
        return Session.DIMS[width.getSelectedItemPosition()];
    }

    /** Kutulari kayitli modelin ayarina getirir; model yoksa 2 katman, 384 noron. */
    private void showModelConfig() {
        int[] c = session.config();
        int layerAt = 1, widthAt = 1;
        if (c != null) {
            for (int i = 0; i < Session.LAYERS.length; i++) if (Session.LAYERS[i] == c[0]) layerAt = i;
            for (int i = 0; i < Session.DIMS.length; i++) if (Session.DIMS[i] == c[1]) widthAt = i;
        }
        layers.setSelection(layerAt);
        width.setSelection(widthAt);
    }

    /** Ayar degistiyse eski modeli silmeden once sorar. */
    private void train() {
        final int l = selectedLayers(), d = selectedDim();
        int[] c = session.config();
        if (c == null || (c[0] == l && c[1] == d)) {
            session.startTraining(l, d);
            return;
        }
        new AlertDialog.Builder(this)
                .setMessage("Ayar değişti. Eski model silinip sıfırdan eğitilsin mi?")
                .setPositiveButton("Evet", new DialogInterface.OnClickListener() {
                    public void onClick(DialogInterface dialog, int which) {
                        session.reset();
                        session.startTraining(l, d);
                    }
                })
                .setNegativeButton("Vazgeç", new DialogInterface.OnClickListener() {
                    public void onClick(DialogInterface dialog, int which) {
                        showModelConfig();
                    }
                })
                .show();
    }

    private void send() {
        final String text = input.getText().toString().trim();
        if (text.length() == 0 || !sendButton.isEnabled()) return;
        input.setText("");
        bubble(text, true);
        sendButton.setEnabled(false);
        final boolean random = creative.isChecked();
        new Thread(new Runnable() {
            public void run() {
                String result;
                try {
                    result = session.reply(text, random);
                } catch (Throwable e) {
                    result = "Hata: " + e;
                }
                final String answer = result;
                ui.post(new Runnable() {
                    public void run() {
                        bubble(answer, false);
                        sendButton.setEnabled(true);
                    }
                });
            }
        }).start();
    }

    private void runExam() {
        toast("Sınav yapılıyor...");
        new Thread(new Runnable() {
            public void run() {
                String result;
                try {
                    result = session.exam();
                } catch (Throwable e) {
                    result = "Hata: " + e;
                }
                final String text = result;
                ui.post(new Runnable() {
                    public void run() {
                        bubble(text, false);
                    }
                });
            }
        }).start();
    }

    private void confirmReset() {
        new AlertDialog.Builder(this)
                .setMessage("Eğitilmiş model silinsin mi?")
                .setPositiveButton("Sil", new DialogInterface.OnClickListener() {
                    public void onClick(DialogInterface d, int which) {
                        session.reset();
                        chat.removeAllViews();
                    }
                })
                .setNegativeButton("Vazgeç", null)
                .show();
    }

    private void pickFile() {
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("*/*");
        try {
            startActivityForResult(i, PICK_FILE);
        } catch (Exception e) {
            toast("Dosya seçici açılamadı: " + e.getMessage());
        }
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (request != PICK_FILE || result != RESULT_OK || data == null) return;
        final Uri uri = data.getData();
        if (uri == null) return;
        try {
            load(Session.readAll(getContentResolver().openInputStream(uri), 4 << 20));
        } catch (Exception e) {
            toast("Dosya okunamadı: " + e.getMessage());
        }
    }

    private void load(byte[] bytes) {
        try {
            String result = session.loadData(bytes);
            session.message = result;
            toast(result);
        } catch (Exception e) {
            toast("Veri yüklenemedi: " + e.getMessage());
        }
    }

    private void toast(String s) {
        Toast.makeText(this, s, Toast.LENGTH_LONG).show();
    }

    private void bubble(String text, boolean mine) {
        TextView t = new TextView(this);
        t.setText(text);
        t.setTextColor(Color.WHITE);
        t.setTextSize(16);
        t.setTextIsSelectable(true);
        t.setPadding(dp(12), dp(8), dp(12), dp(8));
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(mine ? Color.rgb(45, 90, 180) : Color.rgb(48, 48, 58));
        bg.setCornerRadius(dp(14));
        t.setBackground(bg);
        LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        p.gravity = mine ? Gravity.END : Gravity.START;
        p.setMargins(mine ? dp(40) : 0, dp(4), mine ? 0 : dp(40), dp(4));
        chat.addView(t, p);
        scroll.post(new Runnable() {
            public void run() {
                scroll.fullScroll(View.FOCUS_DOWN);
            }
        });
    }

    private Button button(String text, View.OnClickListener listener) {
        Button b = new Button(this);
        b.setText(text);
        b.setAllCaps(false);
        b.setOnClickListener(listener);
        return b;
    }

    private LinearLayout row() {
        LinearLayout r = new LinearLayout(this);
        r.setOrientation(LinearLayout.HORIZONTAL);
        r.setGravity(Gravity.CENTER_VERTICAL);
        return r;
    }

    private LinearLayout.LayoutParams weight() {
        return new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
    }

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }
}
