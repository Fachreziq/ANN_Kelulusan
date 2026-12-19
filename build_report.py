from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether

ss = getSampleStyleSheet()
B = ParagraphStyle("B", parent=ss["Normal"], fontName="Helvetica", fontSize=10.5, leading=15, alignment=TA_JUSTIFY, spaceAfter=6)
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=14, spaceBefore=12, spaceAfter=6, keepWithNext=1, textColor=colors.HexColor("#1F3A5F"))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=11.5, spaceBefore=8, spaceAfter=4)
T  = ParagraphStyle("T", parent=ss["Title"], fontSize=18, leading=23)
C  = ParagraphStyle("C", parent=B, alignment=TA_CENTER, fontSize=9, textColor=colors.HexColor("#444444"))
TC = ParagraphStyle("TC", parent=B, fontSize=9.5, leading=12.5, alignment=0, spaceAfter=0)
TCB= ParagraphStyle("TCB", parent=TC, fontName="Helvetica-Bold")

def tbl(rows, widths, header=True):
    data = [[Paragraph(str(c), TCB if (header and i == 0) else TC) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#999999")), ("VALIGN", (0,0), (-1,-1), "TOP"),
          ("TOPPADDING", (0,0), (-1,-1), 4), ("BOTTOMPADDING", (0,0), (-1,-1), 4)]
    if header: st.append(("BACKGROUND", (0,0), (-1,0), colors.HexColor("#DCE6F2")))
    t.setStyle(TableStyle(st)); return t

def img(path, w):
    from PIL import Image as PI
    iw, ih = PI.open(path).size
    return Image(path, width=w, height=w*ih/iw)

s = []
s += [Paragraph("Laporan Analisis TA-11", T),
      Paragraph("Implementasi Artificial Neural Network (ANN) untuk Prediksi Kelulusan Mahasiswa Tepat Waktu", ParagraphStyle("st", parent=B, alignment=TA_CENTER, fontSize=12)),
      Spacer(1, 6),
      tbl([["Nama", "Fadhly Muhammad Fachrezi"], ["NIM", "301240001"], ["Kelas", "5A"],
           ["Mata Praktikum", "Pembelajaran Mesin (Dosen: Mohammad Bayu Anggara, S.Kom., M.Kom.)"],
           ["Repositori GitHub", "[ISI LINK GITHUB]"], ["Aplikasi (deployment)", "[ISI LINK APLIKASI]"], ["Video demo", "[ISI LINK VIDEO]"]],
          [4.2*cm, 12.3*cm], header=False)]

s += [Paragraph("1. Pendahuluan", H1),
 Paragraph("Tugas ini merealisasikan rancangan TP-11, yaitu klasifikasi biner untuk memprediksi apakah seorang mahasiswa lulus tepat waktu (1) atau terlambat (0). Model yang dibangun adalah Artificial Neural Network (ANN) feed-forward menggunakan TensorFlow/Keras. Fokus tugas adalah menyiapkan data yang sesuai kebutuhan jaringan saraf (imputasi, encoding, scaling), merancang dan melatih arsitektur, membaca kurva pembelajaran untuk mendeteksi overfitting atau underfitting, serta mengevaluasi model dengan metrik yang relevan.", B)]

s += [Paragraph("2. Dataset dan EDA", H1),
 Paragraph("<b>Catatan penting:</b> dataset yang dipakai adalah dataset <b>sintetis</b> sebanyak 2.000 mahasiswa yang dibuat dengan skrip <i>generate_dataset.py</i> (seed 42), karena data kelulusan asli tidak tersedia. Hubungan antara fitur dan target dibuat secara probabilistik (IPK, absensi, dan TOEFL yang lebih tinggi menaikkan peluang lulus tepat waktu) dengan tambahan derau acak. Karena itu hasil pada laporan ini menunjukkan penerapan metodenya, bukan kondisi kelulusan yang sebenarnya.", B),
 tbl([["Kolom", "Tipe", "Keterangan"],
      ["IPK", "Numerik", "Rentang 2,0 sampai 4,0"],
      ["Absensi", "Numerik", "Persentase kehadiran, 40 sampai 100"],
      ["TOEFL", "Numerik", "Skor 310 sampai 677"],
      ["Jalur_Masuk", "Kategori nominal", "SNBP, SNBT, Mandiri"],
      ["Status_Kelulusan", "Target", "Tepat Waktu atau Terlambat"]], [3.5*cm, 3.5*cm, 9.5*cm]),
 Spacer(1, 6),
 Paragraph("Hasil EDA: (a) terdapat sekitar 3% missing value pada tiap kolom IPK, Absensi, dan TOEFL (masing-masing 60 baris); (b) skala fitur berbeda jauh (IPK 0 sampai 4, TOEFL ratusan); (c) target <b>tidak seimbang</b>, yaitu 1.510 Tepat Waktu (75,5%) dan 490 Terlambat (24,5%). Ketidakseimbangan ini berarti akurasi saja tidak cukup untuk menilai model.", B)]

s += [Paragraph("3. Preprocessing", H1),
 tbl([["Tahap", "Metode", "Alasan"],
      ["Encoding target", "LabelEncoder dengan urutan eksplisit (0 = Terlambat, 1 = Tepat Waktu)", "Target biner; urutan disesuaikan dengan TP-11 (default LabelEncoder mengurutkan abjad sehingga akan terbalik)"],
      ["Encoding fitur nominal", "One-Hot Encoding (pd.get_dummies) pada Jalur_Masuk", "Jalur masuk tidak berurutan; label encoding akan menyiratkan urutan palsu. Menambah 3 kolom"],
      ["Split data", "80% latih (1.600) / 20% uji (400), stratified, random_state 42; validation 20% dari data latih otomatis saat fit", "Menjaga proporsi kelas pada kedua subset"],
      ["Imputasi", "SimpleImputer strategi median (fit hanya pada data latih)", "Tidak boleh ada NaN; median tahan terhadap outlier"],
      ["Scaling (wajib)", "StandardScaler pada IPK, Absensi, TOEFL (fit hanya pada data latih)", "Menyetarakan skala agar optimisasi stabil dan tidak didominasi fitur berskala besar"]],
     [3.3*cm, 6.6*cm, 6.6*cm]),
 Spacer(1, 5),
 Paragraph("Imputasi dan scaling dilakukan <b>setelah</b> split dan hanya di-fit pada data latih agar tidak terjadi kebocoran data (<i>data leakage</i>) dari data uji. Setelah tahap ini tidak ada NaN pada data latih maupun uji.", B)]

s += [Paragraph("4. Arsitektur Model", H1),
 Paragraph("Rancangan TP-11 menggunakan satu hidden layer (3-5-1). Ketentuan TA-11 mewajibkan minimal dua hidden layer ReLU, dan One-Hot Encoding menambah jumlah input, sehingga arsitektur disesuaikan menjadi 6-16-8-1.", B),
 tbl([["Layer", "Neuron", "Aktivasi", "Parameter"],
      ["Input", "6 (IPK, Absensi, TOEFL, 3 kolom Jalur_Masuk)", "-", "-"],
      ["Hidden 1 (Dense)", "16", "ReLU", "6x16+16 = 112"],
      ["Hidden 2 (Dense)", "8", "ReLU", "16x8+8 = 136"],
      ["Dropout", "rate 0,2", "-", "0"],
      ["Output (Dense)", "1", "Sigmoid", "8x1+1 = 9"],
      ["<b>Total</b>", "", "", "<b>257</b>"]], [3.6*cm, 6.4*cm, 2.8*cm, 3.7*cm]),
 Spacer(1, 5),
 Paragraph("Sigmoid pada output dipilih karena klasifikasi biner dengan satu neuron menghasilkan probabilitas 0 sampai 1 yang diberi ambang 0,5. ReLU pada hidden layer menyisipkan non-linearitas. Dropout 0,2 ditambahkan sebagai pencegah overfitting sesuai tips tugas.", B)]

s += [Paragraph("5. Konfigurasi Training", H1),
 tbl([["Parameter", "Nilai"],
      ["Optimizer", "Adam, learning rate 0,001"],
      ["Loss function", "binary_crossentropy"],
      ["Epochs / Batch size", "maksimum 100 epoch / 32"],
      ["Validation split", "0,2 (otomatis dari data latih)"],
      ["Early stopping", "monitor val_loss, patience 20, restore_best_weights = True"],
      ["Class weight", "balanced: kelas 0 (Terlambat) = 2,041; kelas 1 (Tepat Waktu) = 0,662"]], [4.5*cm, 12*cm]),
 Spacer(1, 5),
 Paragraph("Pada percobaan pertama tanpa class weight, model hampir selalu menebak kelas mayoritas (recall kelas Terlambat hanya 0,07). Karena itu class weight ditambahkan agar kesalahan pada kelas minoritas dihukum lebih besar. Pelatihan berhenti otomatis pada epoch ke-30, dan bobot terbaik dari epoch ke-10 dipulihkan.", B)]

s += [Paragraph("6. Analisis Kurva Pembelajaran", H1),
 img("model/learning_curves.png", 16.5*cm),
 Paragraph("Gambar 1. Loss dan accuracy, data latih vs validasi", C),
 Paragraph("<b>Loss.</b> Training loss turun terus dari 0,751 menjadi 0,561. Validation loss mencapai nilai terendah 0,520 pada epoch ke-10, lalu naik perlahan menjadi 0,558 pada epoch ke-30. Pola training loss turun sementara validation loss naik adalah tanda awal <b>overfitting</b>. Selisihnya kecil (model hanya memiliki 257 parameter dan memakai Dropout), dan EarlyStopping menghentikan pelatihan lalu memulihkan bobot epoch ke-10, sehingga model akhir tidak memakai bobot yang sudah overfit.", B),
 Paragraph("<b>Accuracy.</b> Validation accuracy turun dari 0,81 menjadi sekitar 0,65 sementara training accuracy bertahan sekitar 0,70. Penurunan ini bukan kerusakan model: pada awal training model masih condong menebak kelas mayoritas (akurasi tinggi karena 75% data berkelas sama), lalu class weight mendorong model mulai mengenali kelas Terlambat sehingga akurasi mentah turun tetapi recall kelas minoritas naik. Ini contoh bahwa akurasi bukan metrik yang tepat untuk data tidak seimbang.", B),
 Paragraph("<b>Underfitting?</b> Nilai loss tidak mendekati nol dan akurasi tidak tinggi, tetapi hal ini wajar karena fitur hanya tiga dan target mengandung derau acak, sehingga ada batas informasi yang bisa dipelajari. Kedua kurva berdekatan, sehingga masalah utamanya bukan kapasitas model yang kurang.", B)]

s += [Paragraph("7. Evaluasi Akhir pada Test Set", H1),
 img("model/confusion_matrix.png", 15*cm),
 Paragraph("Gambar 2. Confusion matrix pada test set (400 sampel)", C),
 tbl([["Kelas", "Precision", "Recall", "F1-score", "Support"],
      ["Terlambat (0)", "0,487", "0,776", "0,598", "98"],
      ["Tepat Waktu (1)", "0,910", "0,735", "0,813", "302"],
      ["Accuracy", "", "", "0,745", "400"],
      ["Macro avg", "0,699", "0,755", "0,706", "400"],
      ["Weighted avg", "0,806", "0,745", "0,761", "400"]], [4.5*cm, 2.9*cm, 2.9*cm, 3.1*cm, 3.1*cm]),
 Spacer(1, 6),
 Paragraph("Dari 98 mahasiswa yang sebenarnya terlambat, model menangkap 76 (recall 77,6%) dan melewatkan 22. Dari 302 mahasiswa yang sebenarnya tepat waktu, 222 diprediksi benar dan 80 salah diprediksi terlambat, sehingga precision kelas Terlambat hanya 48,7% (lebih dari separuh peringatan adalah alarm palsu).", B),
 Paragraph("<b>Temuan penting:</b> akurasi 74,5% sedikit di bawah baseline yang hanya menebak kelas mayoritas (75,5%), sehingga akurasi tidak menunjukkan keunggulan model. Nilai tambah model terlihat pada recall kelas Terlambat (0,776 dibanding 0 pada baseline) dan macro F1 0,706. Dengan class weight, model memilih mengorbankan sebagian akurasi kelas mayoritas demi mendeteksi mahasiswa berisiko terlambat. Pilihan ini cocok jika tujuannya peringatan dini, karena salah menandai mahasiswa aman lebih murah daripada melewatkan mahasiswa berisiko. Perlu diingat bahwa test set hanya 400 sampel sehingga angka-angka ini punya ketidakpastian beberapa persen.", B)]

s += [Paragraph("8. Deployment Aplikasi", H1),
 Paragraph("Model (<i>ann_kelulusan.keras</i>) dan objek preprocessing (imputer, scaler, urutan fitur; <i>preprocessor.joblib</i>) disimpan lalu dimuat oleh aplikasi web Streamlit (<i>app.py</i>). Pengguna memasukkan IPK, absensi, TOEFL, dan jalur masuk. Aplikasi menerapkan one-hot encoding, imputasi, dan scaling yang sama dengan saat training, lalu menampilkan probabilitas dan kelas prediksi (ambang 0,5). Tautan aplikasi: [ISI LINK APLIKASI].", B)]

s += [Paragraph("9. Kesimpulan", H1),
 Paragraph("ANN 6-16-8-1 berhasil dibangun melalui alur lengkap: imputasi, encoding, scaling, training dengan Adam dan binary crossentropy, analisis kurva, dan evaluasi. Kurva menunjukkan tanda awal overfitting setelah epoch ke-10 yang ditangani EarlyStopping dan Dropout. Karena data tidak seimbang, akurasi (74,5%) tidak lebih baik dari baseline (75,5%); penggunaan class weight membuat recall kelas Terlambat mencapai 77,6% dengan macro F1 0,706. Keterbatasan: data sintetis dan hanya tiga fitur utama. Untuk pengembangan lanjut dapat dipakai data kelulusan asli, fitur tambahan (misalnya IPS per semester), penyesuaian ambang keputusan, atau teknik resampling.", B),
 Paragraph("Referensi", H1),
 Paragraph("Anggara, M. B. (2026). <i>Modul Praktikum Pembelajaran Mesin: Modul 11 Artificial Neural Networks (ANN)</i>. Universitas Bale Bandung.<br/>Kapoor, K. (2020). Rain Prediction: ANN. Kaggle.<br/>Qamar, R., &amp; Zardari, B. A. (2023). Artificial Neural Networks: An Overview.", B)]

def foot(c, d):
    c.saveState(); c.setFont("Helvetica", 8); c.setFillColor(colors.grey)
    c.drawString(2*cm, 1.2*cm, "TA-11 ANN - Fadhly Muhammad Fachrezi (301240001)"); c.drawRightString(A4[0]-2*cm, 1.2*cm, f"Halaman {d.page}"); c.restoreState()

SimpleDocTemplate("Laporan_TA11_Fadhly_301240001.pdf", pagesize=A4, leftMargin=2*cm, rightMargin=2*cm, topMargin=2*cm, bottomMargin=2*cm,
                  title="Laporan TA-11 ANN", author="Fadhly Muhammad Fachrezi").build(s, onFirstPage=foot, onLaterPages=foot)
