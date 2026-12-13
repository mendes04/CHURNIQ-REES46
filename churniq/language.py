"""Malay display strings. Keep stored identifiers and model inputs unchanged."""
import streamlit as st

MS = {'The saved prediction model could not be opened: ': 'Gagal membuka model ramalan: ',
 'No customers have been analysed in this session. Start with the historical example or upload a prepared activity file.': 'Belum ada '
                                                                                                                           'analisis. Cuba '
                                                                                                                           'contoh sejarah '
                                                                                                                           'atau muat naik '
                                                                                                                           'fail aktiviti '
                                                                                                                           'pelanggan.',
 'Go to Predict →': 'Ke halaman ramalan →',
 'How do I read the results?': 'Cara membaca keputusan',
 '**Flagged** means the score reached ': '**Ditandai** bermaksud skor mencapai ',
 ' out of 100 in this analysis.': ' daripada 100 dalam analisis ini.',
 '**Priority** helps you decide where to start. Review scores from 70 first, monitor scores from 40 to below 70, and give lower scores less urgency.': '**Keutamaan** '
                                                                                                                                                       'Semak '
                                                                                                                                                       'skor '
                                                                                                                                                       '70 '
                                                                                                                                                       'ke '
                                                                                                                                                       'atas '
                                                                                                                                                       'dahulu. '
                                                                                                                                                       'Pantau '
                                                                                                                                                       'skor '
                                                                                                                                                       '40 '
                                                                                                                                                       'hingga '
                                                                                                                                                       'bawah '
                                                                                                                                                       '70. '
                                                                                                                                                       'Skor '
                                                                                                                                                       'lebih '
                                                                                                                                                       'rendah '
                                                                                                                                                       'kurang '
                                                                                                                                                       'mendesak.',
 '**Records** are snapshots of customer activity. One person can have several records.': '**Rekod** mewakili aktiviti pelanggan pada satu '
                                                                                         'tempoh. Pelanggan boleh mempunyai beberapa '
                                                                                         'rekod.',
 'This file is missing ': 'Fail ini kekurangan ',
 ' customer-behaviour fields required by the current model. A simple order export is not supported yet. Please use the prepared REES46 example or the same feature format used in training.': ' '
                                                                                                                                                                                              'medan '
                                                                                                                                                                                              'aktiviti '
                                                                                                                                                                                              'yang '
                                                                                                                                                                                              'diperlukan. '
                                                                                                                                                                                              'Gunakan '
                                                                                                                                                                                              'contoh '
                                                                                                                                                                                              'REES46 '
                                                                                                                                                                                              'atau '
                                                                                                                                                                                              'fail '
                                                                                                                                                                                              'dengan '
                                                                                                                                                                                              'format '
                                                                                                                                                                                              'latihan '
                                                                                                                                                                                              'yang '
                                                                                                                                                                                              'sama.',
 'View missing field names (technical)': 'Lihat medan yang tiada',
 'Unable to analyse this file: ': 'Gagal menganalisis fail: ',
 'Could not read the example: ': 'Gagal membaca contoh: ',
 'Scoring historical customer activity…': 'Mengira skor aktiviti pelanggan…',
 'Historical data unavailable: ': 'Data sejarah tidak tersedia: ',
 'Menu': 'Menu',
 ' records · ': ' rekod · ',
 'Switch dataset': 'Tukar set data',
 'All customers · latest': 'Semua pelanggan · terkini',
 'All historical records': 'Semua rekod sejarah',
 'Chapter 4 demo · 200': 'Demo Bab 4 · 200',
 '●  Full tuned XGBoost model loaded': '●  Model penuh XGBoost terlaras dimuatkan',
 'Earlier demo model loaded; full candidate not found': 'Model demo digunakan kerana model penuh tiada',
 'REES46 prediction model not loaded': 'Model REES46 belum dimuatkan',
 'Help': 'Bantuan',
 '**Predict:** upload prepared REES46 customer data.  \n**Customers:** search churn risk results.  \n**Local SHAP** shows individual SHAP contributions. **Global SHAP** shows global SHAP importance.  \n**Actions:** plan customer follow-ups.  \n**Order history:** view past orders only.  \n**Model Results:** research metrics.': '**Data '
                                                                                                                                                                                                                                                                                                                                        'dan '
                                                                                                                                                                                                                                                                                                                                        'ramalan** '
                                                                                                                                                                                                                                                                                                                                        'memuatkan '
                                                                                                                                                                                                                                                                                                                                        'fail '
                                                                                                                                                                                                                                                                                                                                        'aktiviti. '
                                                                                                                                                                                                                                                                                                                                        '**Pelanggan** '
                                                                                                                                                                                                                                                                                                                                        'memaparkan '
                                                                                                                                                                                                                                                                                                                                        'skor. '
                                                                                                                                                                                                                                                                                                                                        '**SHAP '
                                                                                                                                                                                                                                                                                                                                        'individu** '
                                                                                                                                                                                                                                                                                                                                        'menerangkan '
                                                                                                                                                                                                                                                                                                                                        'satu '
                                                                                                                                                                                                                                                                                                                                        'skor. '
                                                                                                                                                                                                                                                                                                                                        '**SHAP '
                                                                                                                                                                                                                                                                                                                                        'global** '
                                                                                                                                                                                                                                                                                                                                        'merumuskan '
                                                                                                                                                                                                                                                                                                                                        'semua '
                                                                                                                                                                                                                                                                                                                                        'rekod. '
                                                                                                                                                                                                                                                                                                                                        '**Pemasaran** '
                                                                                                                                                                                                                                                                                                                                        'menyediakan '
                                                                                                                                                                                                                                                                                                                                        'tindakan '
                                                                                                                                                                                                                                                                                                                                        'susulan. '
                                                                                                                                                                                                                                                                                                                                        '**Sejarah '
                                                                                                                                                                                                                                                                                                                                        'pesanan** '
                                                                                                                                                                                                                                                                                                                                        'menunjukkan '
                                                                                                                                                                                                                                                                                                                                        'transaksi '
                                                                                                                                                                                                                                                                                                                                        'lampau. '
                                                                                                                                                                                                                                                                                                                                        '**Prestasi '
                                                                                                                                                                                                                                                                                                                                        'model** '
                                                                                                                                                                                                                                                                                                                                        'memaparkan '
                                                                                                                                                                                                                                                                                                                                        'hasil '
                                                                                                                                                                                                                                                                                                                                        'kajian.',
 'Research prototype · No automatic customer messages': 'Prototaip kajian · Tiada mesej automatik',
 'CUSTOMER RETENTION': 'PENGEKALAN PELANGGAN',
 'Overview': 'Gambaran keseluruhan',
 'Start a review': 'Mulakan semakan',
 'Try the historical example without uploading anything, or bring a prepared REES46 activity file.': 'Cuba contoh sejarah atau muat naik '
                                                                                                     'fail aktiviti REES46.',
 'Try the example →': 'Cuba contoh →',
 'Upload activity data': 'Muat naik data aktiviti',
 'Only have an order history file?': 'Hanya ada fail pesanan?',
 'Explore past sales and repeat buyers. This separate tool does not predict churn.': 'Lihat jualan dan pembeli berulang. Fungsi ini tidak '
                                                                                     'meramal kehilangan pelanggan.',
 'Explore order history →': 'Lihat sejarah pesanan →',
 'Load your saved CHURNIQ model to predict churn.': 'Muatkan model CHURNIQ untuk membuat ramalan.',
 'Example unavailable on this device. Use a prepared activity file.': 'Contoh tiada pada peranti ini. Gunakan fail aktiviti yang '
                                                                      'disediakan.',
 'Historical review includes training data. Use Model results for independent test metrics.': 'Data sejarah termasuk rekod latihan. Lihat '
                                                                                              'Prestasi model untuk keputusan ujian bebas.',
 'Predicted churn is the share of records scoring at least ': 'Peratus ramalan kehilangan merujuk kepada rekod dengan skor '
                                                              'sekurang-kurangnya ',
 '/100. Actual churn may differ.': '/100. Kadar sebenar mungkin berbeza.',
 'SHAP explanations': 'Penjelasan SHAP',
 'See what influenced one score or compare patterns across the entire selection.': 'Lihat faktor yang mempengaruhi satu skor atau '
                                                                                   'bandingkan semua rekod.',
 'Local SHAP · One customer': 'SHAP individu · Seorang pelanggan',
 'Global SHAP · All records': 'SHAP global · Semua rekod',
 'Marketing priorities': 'Keutamaan pemasaran',
 ' high-risk records · Check delivery and support issues before offering an incentive.': ' rekod berisiko tinggi · Semak masalah '
                                                                                         'penghantaran dan khidmat pelanggan sebelum '
                                                                                         'menawarkan insentif.',
 ' records labelled as churn** in the historical data. Check for later purchases before a win-back campaign.': ' rekod berlabel kehilangan '
                                                                                                               'pelanggan** dalam data '
                                                                                                               'sejarah. Semak pembelian '
                                                                                                               'seterusnya sebelum '
                                                                                                               'menghubungi pelanggan '
                                                                                                               'semula.',
 'See recommended actions →': 'Lihat cadangan tindakan →',
 'Customers to review': 'Pelanggan untuk disemak',
 'Highest scores first. Each record represents one customer period.': 'Skor tertinggi dahulu. Setiap rekod mewakili seorang pelanggan '
                                                                      'dalam satu tempoh.',
 'View all customers →': 'Lihat semua pelanggan →',
 'What does the churn percentage mean?': 'Apakah maksud peratus ramalan kehilangan?',
 "This is the share of analysed records flagged by the model's yes/no decision. It is not the observed percentage of customers who churned, and is not an exact probability. The research model's target definition must be confirmed against the REES46 source.": 'Bahagian '
                                                                                                                                                                                                                                                                   'rekod '
                                                                                                                                                                                                                                                                   'yang '
                                                                                                                                                                                                                                                                   'ditandai '
                                                                                                                                                                                                                                                                   'oleh '
                                                                                                                                                                                                                                                                   'model. '
                                                                                                                                                                                                                                                                   'Kadar '
                                                                                                                                                                                                                                                                   'kehilangan '
                                                                                                                                                                                                                                                                   'sebenar '
                                                                                                                                                                                                                                                                   'dan '
                                                                                                                                                                                                                                                                   'kebarangkalian '
                                                                                                                                                                                                                                                                   'tepat '
                                                                                                                                                                                                                                                                   'tidak '
                                                                                                                                                                                                                                                                   'dapat '
                                                                                                                                                                                                                                                                   'ditentukan '
                                                                                                                                                                                                                                                                   'daripada '
                                                                                                                                                                                                                                                                   'angka '
                                                                                                                                                                                                                                                                   'ini. '
                                                                                                                                                                                                                                                                   'Takrif '
                                                                                                                                                                                                                                                                   'asal '
                                                                                                                                                                                                                                                                   'label '
                                                                                                                                                                                                                                                                   'REES46 '
                                                                                                                                                                                                                                                                   'masih '
                                                                                                                                                                                                                                                                   'perlu '
                                                                                                                                                                                                                                                                   'disahkan.',
 'General tips for reducing churn': 'Cara mengekalkan pelanggan',
 '**Keep service smooth:** solve delivery, payment and support problems.  \n**Stay useful:** offer relevant products and reminders where customers agree.  \n**Learn from outcomes:** monitor actual purchases and test whether follow-ups help.': '**Perkhidmatan** '
                                                                                                                                                                                                                                                   'Selesaikan '
                                                                                                                                                                                                                                                   'isu '
                                                                                                                                                                                                                                                   'bayaran, '
                                                                                                                                                                                                                                                   'penghantaran '
                                                                                                                                                                                                                                                   'dan '
                                                                                                                                                                                                                                                   'sokongan. '
                                                                                                                                                                                                                                                   '**Komunikasi** '
                                                                                                                                                                                                                                                   'Kongsi '
                                                                                                                                                                                                                                                   'tawaran '
                                                                                                                                                                                                                                                   'berkaitan '
                                                                                                                                                                                                                                                   'dengan '
                                                                                                                                                                                                                                                   'izin '
                                                                                                                                                                                                                                                   'pelanggan. '
                                                                                                                                                                                                                                                   '**Penilaian** '
                                                                                                                                                                                                                                                   'Pantau '
                                                                                                                                                                                                                                                   'pembelian '
                                                                                                                                                                                                                                                   'seterusnya '
                                                                                                                                                                                                                                                   'untuk '
                                                                                                                                                                                                                                                   'mengukur '
                                                                                                                                                                                                                                                   'kesan.',
 'Other tools and research notes': 'Alat lain dan nota kajian',
 '**Order history:** review actual past transactions, not AI predictions.  \n**Model Results:** show training and SHAP evidence to your supervisor.  \n**Settings:** change the yes/no classification threshold for the next analysis.': '**Sejarah '
                                                                                                                                                                                                                                         'pesanan** '
                                                                                                                                                                                                                                         'menunjukkan '
                                                                                                                                                                                                                                         'transaksi '
                                                                                                                                                                                                                                         'sebenar. '
                                                                                                                                                                                                                                         '**Prestasi '
                                                                                                                                                                                                                                         'model** '
                                                                                                                                                                                                                                         'memaparkan '
                                                                                                                                                                                                                                         'bukti '
                                                                                                                                                                                                                                         'latihan '
                                                                                                                                                                                                                                         'dan '
                                                                                                                                                                                                                                         'SHAP. '
                                                                                                                                                                                                                                         '**Tetapan** '
                                                                                                                                                                                                                                         'mengubah '
                                                                                                                                                                                                                                         'ambang '
                                                                                                                                                                                                                                         'untuk '
                                                                                                                                                                                                                                         'analisis '
                                                                                                                                                                                                                                         'seterusnya.',
 "YOUR STORE'S ORDER HISTORY": 'SEJARAH PESANAN KEDAI',
 'Understand your customers from an orders CSV': 'Analisis pelanggan melalui fail pesanan',
 'Upload ordinary transaction data to see repeat buyers, spending and customers who have not placed an order recently. No AI setup or feature engineering needed for this view.': 'Kenal '
                                                                                                                                                                                  'pasti '
                                                                                                                                                                                  'pembeli '
                                                                                                                                                                                  'berulang, '
                                                                                                                                                                                  'jumlah '
                                                                                                                                                                                  'perbelanjaan '
                                                                                                                                                                                  'dan '
                                                                                                                                                                                  'pelanggan '
                                                                                                                                                                                  'yang '
                                                                                                                                                                                  'lama '
                                                                                                                                                                                  'tidak '
                                                                                                                                                                                  'membeli '
                                                                                                                                                                                  'melalui '
                                                                                                                                                                                  'data '
                                                                                                                                                                                  'transaksi.',
 'Upload a paid-order CSV to explore past purchases. This page does not predict churn; use Predict for AI results.': 'Muat naik CSV '
                                                                                                                     'pesanan berbayar '
                                                                                                                     'untuk melihat '
                                                                                                                     'pembelian lepas. '
                                                                                                                     'Untuk ramalan, buka '
                                                                                                                     'Data dan ramalan.',
 'Download sample order CSV': 'Muat turun contoh CSV pesanan',
 'Upload orders CSV (one row per order or one row per item)': 'Muat naik CSV pesanan (satu baris bagi setiap pesanan atau item)',
 'Use a paid/completed order export. Cancelled, refunded or test orders are not filtered automatically. Data stays in this Streamlit session.': 'Gunakan '
                                                                                                                                                'pesanan '
                                                                                                                                                'berbayar '
                                                                                                                                                'atau '
                                                                                                                                                'selesai. '
                                                                                                                                                'Pesanan '
                                                                                                                                                'dibatalkan, '
                                                                                                                                                'dipulangkan '
                                                                                                                                                'dan '
                                                                                                                                                'ujian '
                                                                                                                                                'tidak '
                                                                                                                                                'ditapis '
                                                                                                                                                'secara '
                                                                                                                                                'automatik. '
                                                                                                                                                'Data '
                                                                                                                                                'kekal '
                                                                                                                                                'dalam '
                                                                                                                                                'sesi '
                                                                                                                                                'ini.',
 'File: **': 'Fail: **',
 ' transaction rows': ' baris transaksi',
 'Preview the imported columns': 'Pratonton lajur',
 '#### Match the columns in your file': '#### Padankan lajur fail',
 'Most fields are detected automatically. Please confirm them before analysing.': 'Kebanyakan medan dikesan secara automatik. Sahkan '
                                                                                  'dahulu.',
 'Customer identifier': 'ID pelanggan',
 'A customer ID or customer email; required to group orders by person.': 'Gunakan ID atau e-mel untuk mengumpulkan pesanan mengikut '
                                                                         'pelanggan.',
 'Order number or ID': 'Nombor atau ID pesanan',
 'Important when a single order has multiple item rows. Without an order ID, each row is treated as a separate order.': 'Penting jika satu '
                                                                                                                        'pesanan '
                                                                                                                        'melibatkan '
                                                                                                                        'beberapa item.',
 'Date the order was placed': 'Tarikh pesanan',
 'Order value (optional)': 'Nilai pesanan (pilihan)',
 'How is order value recorded?': 'Bagaimanakah nilai pesanan direkodkan?',
 'For Shopify-style exports where order Total repeats across lines, choose the first option. For line-item subtotals, choose the second.': 'Jika '
                                                                                                                                           'jumlah '
                                                                                                                                           'pesanan '
                                                                                                                                           'diulang '
                                                                                                                                           'untuk '
                                                                                                                                           'setiap '
                                                                                                                                           'item, '
                                                                                                                                           'pilih '
                                                                                                                                           'jumlah '
                                                                                                                                           'pesanan.',
 'Count customers with no orders for at least this many days': 'Kira pelanggan tanpa pesanan sekurang-kurangnya (hari)',
 'This is a descriptive filter, not a prediction of future behaviour.': 'Penapis sejarah ini tidak meramalkan pembelian.',
 'Measure activity as of': 'Tarikh rujukan aktiviti',
 'Defaults to the latest order date in your file, so historical exports are not mistaken for current activity.': 'Tarikh lalai ialah '
                                                                                                                 'tarikh pesanan terakhir '
                                                                                                                 'dalam fail.',
 'The date column could not be interpreted. Check the column mapping.': 'Tarikh tidak dapat dibaca. Semak format tarikh.',
 'Analyse order history': 'Analisis sejarah pesanan',
 'Order history analysed. These are observed facts, not AI predictions.': 'Analisis selesai. Angka ini menunjukkan pembelian lepas.',
 'Unable to read or analyse this orders file: ': 'Gagal membaca atau menganalisis pesanan: ',
 "Your store's buying activity": 'Aktiviti pembelian di kedai',
 'Source: ': 'Sumber: ',
 ' · As of ': ' · Sehingga ',
 ' · Recent activity means an order within ': ' · Tempoh aktiviti terkini ialah ',
 ' days': ' hari',
 'Customers in file': 'Pelanggan dalam fail',
 'Orders counted': 'Jumlah pesanan',
 'No order in ': 'Tiada pesanan selama ',
 '+ days': ' hari atau lebih',
 'Order value in file (same currency as upload)': 'Nilai pesanan dalam mata wang asal',
 'No order ID was selected, so CHURNIQ counted each transaction row as a separate order. This can overcount orders when an export has multiple rows per order.': 'Tanpa '
                                                                                                                                                                 'ID '
                                                                                                                                                                 'pesanan, '
                                                                                                                                                                 'setiap '
                                                                                                                                                                 'baris '
                                                                                                                                                                 'dikira '
                                                                                                                                                                 'sebagai '
                                                                                                                                                                 'satu '
                                                                                                                                                                 'pesanan.',
 'The values include all uploaded rows. Remove cancelled, refunded and test orders before importing if they should not count as purchases. Use a single currency when interpreting order totals.': 'Semua '
                                                                                                                                                                                                   'baris '
                                                                                                                                                                                                   'dimasukkan. '
                                                                                                                                                                                                   'Buang '
                                                                                                                                                                                                   'pesanan '
                                                                                                                                                                                                   'ujian, '
                                                                                                                                                                                                   'pembatalan '
                                                                                                                                                                                                   'dan '
                                                                                                                                                                                                   'bayaran '
                                                                                                                                                                                                   'balik '
                                                                                                                                                                                                   'dahulu.',
 'How long has it been since customers last ordered?': 'Tempoh sejak pesanan terakhir',
 'Number of customers': 'Bilangan pelanggan',
 'Customers who have not ordered recently': 'Pelanggan yang lama tidak membeli',
 'Download order-history summary': 'Muat turun ringkasan pesanan',
 'This identifies past ordering behaviour only. It cannot tell you whether a customer will make a purchase in the next four weeks.': 'Analisis '
                                                                                                                                     'ini '
                                                                                                                                     'menunjukkan '
                                                                                                                                     'corak '
                                                                                                                                     'pesanan '
                                                                                                                                     'lalu '
                                                                                                                                     'sahaja.',
 'Is this order history ready for AI predictions?': 'Adakah sejarah pesanan sesuai untuk ramalan AI?',
 'A real four-week prediction model needs enough **older purchases** to learn from and **later purchases** to check its answers. We check whether your file could support that type of experiment; this page does not train or apply a model.': 'Model '
                                                                                                                                                                                                                                                'empat '
                                                                                                                                                                                                                                                'minggu '
                                                                                                                                                                                                                                                'memerlukan '
                                                                                                                                                                                                                                                'sejarah '
                                                                                                                                                                                                                                                'pembelian '
                                                                                                                                                                                                                                                'yang '
                                                                                                                                                                                                                                                'mencukupi '
                                                                                                                                                                                                                                                'dan '
                                                                                                                                                                                                                                                'tempoh '
                                                                                                                                                                                                                                                'susulan '
                                                                                                                                                                                                                                                'untuk '
                                                                                                                                                                                                                                                'mengukur '
                                                                                                                                                                                                                                                'pembelian '
                                                                                                                                                                                                                                                'seterusnya.',
 'Run the order-history analysis above to inspect training readiness.': 'Jalankan analisis pesanan untuk menyemak data.',
 'Training-readiness check could not be completed: ': 'Semakan kesediaan latihan gagal: ',
 'Order history': 'Sejarah pesanan',
 'Distinct buyers': 'Pembeli unik',
 'Historical training records': 'Rekod latihan sejarah',
 'This file passes the initial size and history checks. A separately validated model-training procedure is still required.': 'Fail '
                                                                                                                             'melepasi '
                                                                                                                             'semakan awal '
                                                                                                                             'saiz dan '
                                                                                                                             'sejarah. '
                                                                                                                             'Pengesahan '
                                                                                                                             'lanjut masih '
                                                                                                                             'diperlukan.',
 'Not enough evidence to train a reliable four-week prediction model from this file yet. Use a longer paid-order export with more customers and repeat purchases.': 'Bukti '
                                                                                                                                                                    'belum '
                                                                                                                                                                    'mencukupi '
                                                                                                                                                                    'untuk '
                                                                                                                                                                    'melatih '
                                                                                                                                                                    'model '
                                                                                                                                                                    'ramalan '
                                                                                                                                                                    'empat '
                                                                                                                                                                    'minggu '
                                                                                                                                                                    'yang '
                                                                                                                                                                    'boleh '
                                                                                                                                                                    'dipercayai.',
 'How future-purchase examples would be prepared': 'Penyediaan contoh pembelian seterusnya',
 'At each historical checkpoint, CHURNIQ would calculate order counts and how recently each customer bought using **only past orders**. It would then inspect the next 28 days to label whether a purchase occurred. The resulting labels are for retrospective training, not predictions.': 'Pada '
                                                                                                                                                                                                                                                                                             'setiap '
                                                                                                                                                                                                                                                                                             'tarikh '
                                                                                                                                                                                                                                                                                             'rujukan, '
                                                                                                                                                                                                                                                                                             'gunakan '
                                                                                                                                                                                                                                                                                             'sejarah '
                                                                                                                                                                                                                                                                                             'terdahulu '
                                                                                                                                                                                                                                                                                             'dan '
                                                                                                                                                                                                                                                                                             'semak '
                                                                                                                                                                                                                                                                                             'pembelian '
                                                                                                                                                                                                                                                                                             'dalam '
                                                                                                                                                                                                                                                                                             'empat '
                                                                                                                                                                                                                                                                                             'minggu '
                                                                                                                                                                                                                                                                                             'berikutnya.',
 'Examples with no order in the following four weeks: ': 'Contoh tanpa pesanan dalam empat minggu berikutnya: ',
 '. Examples with an order: ': '. Contoh dengan pesanan: ',
 'These checks are illustrative, not a validation certificate. The store must confirm that the export covers every paid order for the complete 28-day future window; the last order date alone cannot prove that. Cancelled and refunded orders must be filtered correctly. No REES46 XGBoost model or calibrated probability is applied to these rows.': 'Semakan '
                                                                                                                                                                                                                                                                                                                                                          'ini '
                                                                                                                                                                                                                                                                                                                                                          'hanya '
                                                                                                                                                                                                                                                                                                                                                          'panduan. '
                                                                                                                                                                                                                                                                                                                                                          'Sahkan '
                                                                                                                                                                                                                                                                                                                                                          'semua '
                                                                                                                                                                                                                                                                                                                                                          'pesanan '
                                                                                                                                                                                                                                                                                                                                                          'berbayar '
                                                                                                                                                                                                                                                                                                                                                          'sepanjang '
                                                                                                                                                                                                                                                                                                                                                          '28 '
                                                                                                                                                                                                                                                                                                                                                          'hari '
                                                                                                                                                                                                                                                                                                                                                          'berikutnya '
                                                                                                                                                                                                                                                                                                                                                          'dan '
                                                                                                                                                                                                                                                                                                                                                          'tapis '
                                                                                                                                                                                                                                                                                                                                                          'pembatalan '
                                                                                                                                                                                                                                                                                                                                                          'serta '
                                                                                                                                                                                                                                                                                                                                                          'bayaran '
                                                                                                                                                                                                                                                                                                                                                          'balik. '
                                                                                                                                                                                                                                                                                                                                                          'Skor '
                                                                                                                                                                                                                                                                                                                                                          'XGBoost '
                                                                                                                                                                                                                                                                                                                                                          'REES46 '
                                                                                                                                                                                                                                                                                                                                                          'tidak '
                                                                                                                                                                                                                                                                                                                                                          'digunakan '
                                                                                                                                                                                                                                                                                                                                                          'di '
                                                                                                                                                                                                                                                                                                                                                          'sini.',
 'CUSTOMER ACTIVITY': 'AKTIVITI PELANGGAN',
 'Predict churn': 'Ramalan kehilangan pelanggan',
 'Upload customer data and see who may need attention.': 'Muat naik aktiviti untuk mengenal pasti pelanggan yang memerlukan perhatian.',
 'Upload a prepared REES46-style activity CSV, or try the example. Ordinary store order exports are not ready for this model.': 'Gunakan '
                                                                                                                                'CSV '
                                                                                                                                'aktiviti '
                                                                                                                                'dalam '
                                                                                                                                'format '
                                                                                                                                'REES46 '
                                                                                                                                'atau cuba '
                                                                                                                                'contoh. '
                                                                                                                                'Fail '
                                                                                                                                'pesanan '
                                                                                                                                'biasa '
                                                                                                                                'tidak '
                                                                                                                                'serasi '
                                                                                                                                'dengan '
                                                                                                                                'model '
                                                                                                                                'ini.',
 'The prediction model has not been loaded. Check that artifacts/churniq_rees46.joblib exists.': 'Model belum dimuatkan. Semak fail model '
                                                                                                 'dalam folder artifacts.',
 '**REES46 archive** · Use the latest period for one row per customer. All periods includes repeated customers and training records.': '**Arkib '
                                                                                                                                       'REES46** '
                                                                                                                                       '· '
                                                                                                                                       'Tempoh '
                                                                                                                                       'terkini '
                                                                                                                                       'memaparkan '
                                                                                                                                       'satu '
                                                                                                                                       'rekod '
                                                                                                                                       'setiap '
                                                                                                                                       'pelanggan. '
                                                                                                                                       'Semua '
                                                                                                                                       'tempoh '
                                                                                                                                       'merangkumi '
                                                                                                                                       'pelanggan '
                                                                                                                                       'berulang '
                                                                                                                                       'dan '
                                                                                                                                       'rekod '
                                                                                                                                       'latihan.',
 'All customers · latest period': 'Semua pelanggan · tempoh terkini',
 'All historical periods': 'Semua tempoh sejarah',
 'Historical example ready. These records were held out of training.': 'Contoh sejarah sedia. Rekod ini diasingkan daripada latihan.',
 'Choose data': 'Pilih data',
 'Upload your prepared file': 'Muat naik fail',
 'Try an example': 'Cuba contoh',
 'Choose customer-activity CSV': 'Pilih CSV aktiviti pelanggan',
 'File ready: **': 'Fail sedia: **',
 ' customer records**.': ' rekod pelanggan**.',
 ' required activity fields are missing.': ' medan aktiviti wajib tiada.',
 'See the technical fields required': 'Lihat senarai medan wajib',
 'Which column identifies your customers?': 'Lajur manakah yang mengenal pasti pelanggan?',
 'This file contains historical outcome labels. They are not used by the model, but this is a retrospective check, not a future prediction demonstration.': 'Fail '
                                                                                                                                                            'mengandungi '
                                                                                                                                                            'label '
                                                                                                                                                            'sejarah. '
                                                                                                                                                            'Model '
                                                                                                                                                            'tidak '
                                                                                                                                                            'menggunakannya. '
                                                                                                                                                            'Analisis '
                                                                                                                                                            'ini '
                                                                                                                                                            'bersifat '
                                                                                                                                                            'retrospektif.',
 'Check customer risk': 'Semak risiko pelanggan',
 'Customer analysis complete. View results below or on Home.': 'Analisis selesai. Lihat keputusan di bawah atau pada halaman utama.',
 'Could not read the customer file: ': 'Gagal membaca fail pelanggan: ',
 "Explore CHURNIQ with prepared **historical held-out REES46 records**. They represent past records excluded from the original grouped model's training and are not live customers.": 'Terokai '
                                                                                                                                                                                      '**rekod '
                                                                                                                                                                                      'sejarah '
                                                                                                                                                                                      'REES46** '
                                                                                                                                                                                      'yang '
                                                                                                                                                                                      'diasingkan '
                                                                                                                                                                                      'daripada '
                                                                                                                                                                                      'latihan '
                                                                                                                                                                                      'model. '
                                                                                                                                                                                      'Rekod '
                                                                                                                                                                                      'ini '
                                                                                                                                                                                      'bukan '
                                                                                                                                                                                      'data '
                                                                                                                                                                                      'langsung.',
 'Analyse example customers': 'Analisis contoh pelanggan',
 'The local example file is not available. Generate it using python -m scripts.export_holdout_cohort, or upload a prepared file.': 'Fail '
                                                                                                                                   'contoh '
                                                                                                                                   'tiada. '
                                                                                                                                   'Jana '
                                                                                                                                   'melalui '
                                                                                                                                   'python '
                                                                                                                                   '-m '
                                                                                                                                   'scripts.export_holdout_cohort '
                                                                                                                                   'atau '
                                                                                                                                   'muat '
                                                                                                                                   'naik '
                                                                                                                                   'fail '
                                                                                                                                   'yang '
                                                                                                                                   'sesuai.',
 'Your customer results': 'Keputusan pelanggan',
 'The highest model scores appear first. Each row represents one customer period. A customer may appear more than once.': 'Skor tertinggi '
                                                                                                                          'dahulu. Setiap '
                                                                                                                          'baris mewakili '
                                                                                                                          'satu tempoh dan '
                                                                                                                          'pelanggan boleh '
                                                                                                                          'muncul beberapa '
                                                                                                                          'kali.',
 ' · Showing the top ': ' · Memaparkan ',
 ' of ': ' daripada ',
 ' records': ' rekod',
 'Explain the highest score →': 'Terangkan skor tertinggi →',
 'Review the full customer list →': 'Semak senarai penuh →',
 'CUSTOMER PRIORITIES': 'KEUTAMAAN PELANGGAN',
 'Your customers': 'Senarai pelanggan',
 'Search, review and export churn risk results.': 'Cari, semak dan eksport keputusan risiko.',
 'Period 0 is the latest. A flag is a prediction. The historical outcome is the original dataset label.': 'Tempoh 0 ialah yang terkini. '
                                                                                                          'Tanda model ialah ramalan. '
                                                                                                          'Hasil sejarah ialah label asal '
                                                                                                          'set data.',
 'Find the customers you want to review': 'Cari pelanggan untuk disemak',
 'Show customers marked': 'Pilih keutamaan',
 'Search customer ID': 'Cari ID pelanggan',
 'Enter any part of the customer ID': 'Masukkan sebahagian ID pelanggan',
 'Only show records flagged by the model': 'Paparkan rekod yang ditandai sahaja',
 'No matches. Clear the search, select more priorities or turn off the flag filter.': 'Tiada padanan. Kosongkan carian, pilih keutamaan '
                                                                                      'lain atau matikan penapis.',
 ' matching customer records': ' rekod sepadan',
 'Recommended next steps': 'Cadangan tindakan',
 'No customers match the current filters.': 'Tiada pelanggan sepadan dengan penapis.',
 'General suggestions. Review real customer history first.': 'Semak sejarah pelanggan sebelum bertindak.',
 'Explain one customer': 'Terangkan seorang pelanggan',
 'Choose a record to explain': 'Pilih rekod',
 'Choose from the first 500 matches. Search by ID above to reach any record.': 'Pilih daripada 500 padanan pertama. Cari mengikut ID untuk '
                                                                               'mengakses rekod lain.',
 'Explain churn score →': 'Terangkan skor risiko →',
 'Download this customer list (CSV)': 'Muat turun senarai pelanggan (CSV)',
 'ALL SELECTED RECORDS': 'SEMUA REKOD TERPILIH',
 'Global SHAP explanations': 'Penjelasan SHAP global',
 'Which shopping behaviours influenced scores most across these records?': 'Tingkah laku manakah yang paling mempengaruhi skor '
                                                                           'keseluruhan?',
 'What influences churn scores most?': 'Faktor utama skor risiko',
 'All ': 'Semua ',
 ' customer IDs. Each record has equal weight.': ' ID pelanggan. Setiap rekod diberi pemberat yang sama.',
 'Calculating SHAP across every selected record…': 'Mengira SHAP untuk semua rekod…',
 'Top 10 by average absolute influence. Longer bars mean stronger effects in either direction.': '10 faktor mengikut purata pengaruh '
                                                                                                 'mutlak. Bar lebih panjang menunjukkan '
                                                                                                 'pengaruh lebih kuat dalam kedua-dua '
                                                                                                 'arah.',
 'All selected records contribute to these averages. It measures influence, not whether a signal increases or decreases risk.': 'Purata '
                                                                                                                                'merangkumi '
                                                                                                                                'semua '
                                                                                                                                'rekod '
                                                                                                                                'terpilih. '
                                                                                                                                'Carta '
                                                                                                                                'menunjukkan '
                                                                                                                                'kekuatan '
                                                                                                                                'pengaruh '
                                                                                                                                'tanpa '
                                                                                                                                'menunjukkan '
                                                                                                                                'arahnya.',
 'See feature names and exact values': 'Lihat nama ciri dan nilai tepat',
 'Mean absolute SHAP contributions are measured in log-odds. These associations do not prove cause and effect.': 'Purata sumbangan mutlak '
                                                                                                                 'SHAP diukur dalam log '
                                                                                                                 'odds. Hubungan ini tidak '
                                                                                                                 'membuktikan sebab dan '
                                                                                                                 'akibat.',
 'Could not compute global SHAP values: ': 'Gagal mengira SHAP global: ',
 'Explain one customer →': 'Terangkan seorang pelanggan →',
 'LOCAL SHAP  /  ONE RECORD': 'SHAP INDIVIDU / SATU REKOD',
 'Local SHAP explanation': 'Penjelasan SHAP individu',
 'See the main signals behind the prediction and choose a next step.': 'Kenal pasti faktor utama ramalan dan pilih tindakan susulan.',
 'Find any customer by ID': 'Cari pelanggan mengikut ID',
 'Type an ID or part of it': 'Taip ID penuh atau sebahagiannya',
 'No matching customer. Try a shorter ID.': 'Tiada padanan. Cuba ID lebih pendek.',
 'Choose a customer record': 'Pilih rekod pelanggan',
 'Search by ID to narrow the first 500 results. Period 0 is the latest.': 'Cari mengikut ID untuk mengecilkan senarai 500 rekod pertama. '
                                                                          'Tempoh 0 ialah yang terkini.',
 'Churn risk score': 'Skor risiko kehilangan',
 'Review priority': 'Keutamaan semakan',
 'Why this score?': 'Mengapa skor ini diberikan?',
 'SHAP compares this record with the model’s usual prediction. Each signal can push the score up or down.': 'SHAP membandingkan rekod ini '
                                                                                                            'dengan ramalan biasa model. '
                                                                                                            'Setiap faktor boleh menaikkan '
                                                                                                            'atau menurunkan skor.',
 "No single risk-increasing signal stands out. Check the customer's history.": 'Tiada faktor peningkatan risiko yang ketara. Semak sejarah '
                                                                               'pelanggan.',
 'Longer bars have more influence. Left lowers the score. Right raises it. These are model signals, not proven causes.': 'Bar lebih '
                                                                                                                         'panjang '
                                                                                                                         'menunjukkan '
                                                                                                                         'pengaruh lebih '
                                                                                                                         'kuat. Kiri '
                                                                                                                         'menurunkan skor, '
                                                                                                                         'kanan menaikkan '
                                                                                                                         'skor. Faktor '
                                                                                                                         'model tidak '
                                                                                                                         'membuktikan '
                                                                                                                         'punca.',
 'Recommended action': 'Cadangan tindakan',
 'What to check from SHAP signals': 'Semakan berdasarkan SHAP',
 "SHAP explains the model's score, not the cause of churn. Review real orders and customer needs before taking action.": 'SHAP menerangkan '
                                                                                                                         'skor model. '
                                                                                                                         'Semak pesanan '
                                                                                                                         'dan keperluan '
                                                                                                                         'sebenar '
                                                                                                                         'pelanggan '
                                                                                                                         'sebelum '
                                                                                                                         'bertindak.',
 'Explore the detailed influence chart (advanced)': 'Lihat carta pengaruh terperinci',
 'Open follow-up planner →': 'Buka perancang susulan →',
 'Compare with the whole sample': 'Bandingkan dengan semua rekod',
 'Technical explanation (for researchers)': 'Penjelasan teknikal untuk penyelidik',
 'Method: SHAP. The underlying contributions are in model log-odds, not percentage points.': 'Kaedah SHAP menggunakan log odds untuk '
                                                                                             'mengukur sumbangan setiap ciri, bukan mata '
                                                                                             'peratusan.',
 'Could not explain this prediction: ': 'Gagal menerangkan ramalan: ',
 'RECOMMENDED ACTIONS': 'CADANGAN TINDAKAN',
 'What can your store do?': 'Apakah tindakan yang sesuai?',
 'Simple ideas to help keep customers coming back.': 'Cadangan untuk menggalakkan pelanggan kembali.',
 'Overall retention plan': 'Pelan pengekalan pelanggan',
 'These are general business suggestions, not proven solutions. Use customer consent and check real outcomes before claiming success.': 'Cadangan '
                                                                                                                                        'umum '
                                                                                                                                        'ini '
                                                                                                                                        'belum '
                                                                                                                                        'terbukti '
                                                                                                                                        'berkesan. '
                                                                                                                                        'Dapatkan '
                                                                                                                                        'izin '
                                                                                                                                        'pelanggan '
                                                                                                                                        'dan '
                                                                                                                                        'pantau '
                                                                                                                                        'hasil '
                                                                                                                                        'sebenar.',
 'Selected record · ': 'Rekod dipilih · ',
 'Review this score': 'Semak skor ini',
 'Recommended actions for your customers': 'Cadangan tindakan untuk pelanggan',
 ' high-priority and ': ' rekod keutamaan tinggi dan ',
 ' medium-priority records to review.': ' rekod keutamaan sederhana untuk disemak.',
 'Historical outcomes are separate from model flags. Use the latest period to avoid repeated contacts.': 'Hasil sejarah berbeza daripada '
                                                                                                         'tanda model. Gunakan tempoh '
                                                                                                         'terkini untuk mengelakkan '
                                                                                                         'hubungan berulang.',
 'Choose a marketing audience': 'Pilih kumpulan sasaran',
 ' customer IDs': ' ID pelanggan',
 'No records match this audience.': 'Tiada rekod untuk kumpulan ini.',
 'Download action list (CSV)': 'Muat turun senarai tindakan (CSV)',
 'What should I do for each risk level?': 'Apakah tindakan bagi setiap tahap risiko?',
 'Actions are suggestions based on risk groups, not individually validated treatments. SHAP shows model signals, not a proven cause or guaranteed fix. CHURNIQ does not send messages automatically.': 'Cadangan '
                                                                                                                                                                                                       'berdasarkan '
                                                                                                                                                                                                       'kumpulan '
                                                                                                                                                                                                       'risiko. '
                                                                                                                                                                                                       'SHAP '
                                                                                                                                                                                                       'tidak '
                                                                                                                                                                                                       'membuktikan '
                                                                                                                                                                                                       'punca '
                                                                                                                                                                                                       'atau '
                                                                                                                                                                                                       'menjamin '
                                                                                                                                                                                                       'hasil. '
                                                                                                                                                                                                       'CHURNIQ '
                                                                                                                                                                                                       'tidak '
                                                                                                                                                                                                       'menghantar '
                                                                                                                                                                                                       'mesej '
                                                                                                                                                                                                       'secara '
                                                                                                                                                                                                       'automatik.',
 'View customers →': 'Lihat pelanggan →',
 'FOR RESEARCHERS AND SUPERVISORS': 'UNTUK PENYELIDIK DAN PENYELIA',
 'Model results': 'Prestasi model',
 'View model comparisons, SHAP and the training setup.': 'Lihat perbandingan model, SHAP dan tetapan latihan.',
 'Technical evidence for your thesis. Choose a tab below.': 'Bukti teknikal kajian. Pilih tab di bawah.',
 'Model comparison': 'Perbandingan model',
 'Calibration study': 'Kajian penentukuran',
 'Future-period test': 'Ujian tempoh akan datang',
 'Technical details': 'Butiran teknikal',
 'No saved model is currently loaded.': 'Tiada model dimuatkan.',
 'Saved test results · ': 'Keputusan ujian tersimpan · ',
 ' · independent of your upload': ' · bebas daripada fail dimuat naik',
 'Accuracy': 'Ketepatan',
 'F1 score': 'Skor F1',
 'ROC-AUC': 'ROC-AUC',
 'Accuracy counts correct decisions. F1 balances missed churn cases and false alarms. ROC-AUC measures how well the model ranks the two groups.': 'Ketepatan '
                                                                                                                                                  'mengukur '
                                                                                                                                                  'keputusan '
                                                                                                                                                  'yang '
                                                                                                                                                  'betul. '
                                                                                                                                                  'F1 '
                                                                                                                                                  'mengimbangi '
                                                                                                                                                  'kes '
                                                                                                                                                  'terlepas '
                                                                                                                                                  'dan '
                                                                                                                                                  'amaran '
                                                                                                                                                  'palsu. '
                                                                                                                                                  'ROC-AUC '
                                                                                                                                                  'mengukur '
                                                                                                                                                  'keupayaan '
                                                                                                                                                  'membezakan '
                                                                                                                                                  'kedua-dua '
                                                                                                                                                  'kelas.',
 "ROC curves for the loaded model's training experiment": 'Lengkung ROC eksperimen latihan model',
 'False positive rate': 'Kadar positif palsu',
 'True positive rate': 'Kadar positif benar',
 'Customer-group held-out evaluation is not the same as out-of-time evaluation.': 'Penilaian pelanggan berasingan berbeza daripada '
                                                                                  'penilaian merentas masa.',
 'These results come from a separate experimental model. They do NOT calibrate the predictions shown on the business pages, and they are not a future-period calibration test.': 'Keputusan '
                                                                                                                                                                                 'ini '
                                                                                                                                                                                 'daripada '
                                                                                                                                                                                 'model '
                                                                                                                                                                                 'eksperimen '
                                                                                                                                                                                 'berasingan. '
                                                                                                                                                                                 'Skor '
                                                                                                                                                                                 'halaman '
                                                                                                                                                                                 'perniagaan '
                                                                                                                                                                                 'tidak '
                                                                                                                                                                                 'ditentukur '
                                                                                                                                                                                 'dan '
                                                                                                                                                                                 'ujian '
                                                                                                                                                                                 'ini '
                                                                                                                                                                                 'tidak '
                                                                                                                                                                                 'menggunakan '
                                                                                                                                                                                 'tempoh '
                                                                                                                                                                                 'akan '
                                                                                                                                                                                 'datang.',
 'The saved file is not the full customer-disjoint calibration report.': 'Fail bukan laporan penuh penentukuran pelanggan berasingan.',
 'Original ECE': 'ECE asal',
 'Calibrated ECE': 'ECE selepas penentukuran',
 'Calibrated Brier score': 'Skor Brier selepas penentukuran',
 ' training customers · ': ' pelanggan latihan · ',
 ' calibration customers · ': ' pelanggan penentukuran · ',
 ' evaluation customers (all distinct)': ' pelanggan penilaian (semuanya berbeza)',
 'Expected Calibration Error (lower is better)': 'Ralat penentukuran jangkaan (lebih rendah lebih baik)',
 'This is an exploratory pooled-period experiment. It cannot establish calibration reliability on future periods.': 'Eksperimen ini '
                                                                                                                    'menggabungkan '
                                                                                                                    'beberapa tempoh untuk '
                                                                                                                    'penerokaan.',
 'Calibration report could not be shown: ': 'Gagal memaparkan laporan penentukuran: ',
 'No full calibration report found. Place rees46_calibration_full.json in data/reports/ to display the experiment.': 'Laporan penentukuran '
                                                                                                                     'penuh tiada. Semak '
                                                                                                                     'data/reports.',
 'This report is from a separately trained historical-only experiment, not the model currently serving predictions.': 'Laporan ini '
                                                                                                                      'daripada model '
                                                                                                                      'sejarah yang '
                                                                                                                      'dilatih secara '
                                                                                                                      'berasingan.',
 'Expected the full out-of-time experiment report.': 'Laporan penuh ujian merentas masa diperlukan.',
 'Training pool: ': 'Set latihan: ',
 ' records from earlier periods. Newer evaluation period: ': ' rekod tempoh terdahulu. Penilaian terkini: ',
 ' records.': ' rekod.',
 'The newest period contains a different mix of purchasing and non-purchasing customers. This affects performance and calibration.': 'Tempoh '
                                                                                                                                     'terkini '
                                                                                                                                     'melibatkan '
                                                                                                                                     'kumpulan '
                                                                                                                                     'pelanggan '
                                                                                                                                     'yang '
                                                                                                                                     'berbeza. '
                                                                                                                                     'Tafsir '
                                                                                                                                     'keputusan '
                                                                                                                                     'dengan '
                                                                                                                                     'berhati-hati.',
 'Full time-based evaluation details': 'Butiran penilaian merentas masa',
 'Temporal report could not be shown: ': 'Gagal memaparkan laporan masa: ',
 'Full temporal report not found at data/reports/rees46_temporal_full.json.': 'Laporan masa penuh tiada di data/reports.',
 '**Loaded model:**': '**Model dimuatkan**',
 '**Model file:**': '**Fail model**',
 '**Model experiment:**': '**Eksperimen model**',
 '**Thesis churn definition:**': '**Takrif kehilangan pelanggan dalam tesis**',
 '**Current code target definition:**': '**Takrif sasaran kod semasa**',
 '**Saved target column:**': '**Lajur sasaran tersimpan**',
 '**Source records:**': '**Rekod sumber**',
 '**Training records:**': '**Rekod latihan**',
 '**Test records:**': '**Rekod ujian**',
 '**Data split:**': '**Pembahagian data**',
 "SHAP shows model attribution, not the cause of customer behaviour. The current model's risk scores are not production-calibrated.": 'SHAP '
                                                                                                                                      'menunjukkan '
                                                                                                                                      'sumbangan '
                                                                                                                                      'kepada '
                                                                                                                                      'skor '
                                                                                                                                      'model. '
                                                                                                                                      'Skor '
                                                                                                                                      'ini '
                                                                                                                                      'belum '
                                                                                                                                      'ditentukur '
                                                                                                                                      'untuk '
                                                                                                                                      'kegunaan '
                                                                                                                                      'operasi '
                                                                                                                                      'sebenar.',
 'For reproducibility, train models using the offline CLI scripts. This dashboard intentionally avoids overwriting the active model from a browser.': 'Latihan '
                                                                                                                                                      'model '
                                                                                                                                                      'dilakukan '
                                                                                                                                                      'melalui '
                                                                                                                                                      'skrip '
                                                                                                                                                      'luar '
                                                                                                                                                      'talian. '
                                                                                                                                                      'Papan '
                                                                                                                                                      'pemuka '
                                                                                                                                                      'tidak '
                                                                                                                                                      'menulis '
                                                                                                                                                      'ganti '
                                                                                                                                                      'model '
                                                                                                                                                      'aktif.',
 'PREFERENCES': 'PILIHAN',
 'Review settings': 'Tetapan',
 'Control how CHURNIQ labels its predictions, or clear the current customer analysis.': 'Ubah cara ramalan ditandai atau kosongkan '
                                                                                        'analisis semasa.',
 'How customer priorities are assigned': 'Cara menentukan keutamaan pelanggan',
 '**Needs attention:** score of 70–100.  **Keep an eye on:** score of 40–69.9.  **Lower priority:** below 40.': '**Perlu perhatian** 70 '
                                                                                                                'hingga 100. **Pantau** 40 '
                                                                                                                'hingga bawah 70. '
                                                                                                                '**Keutamaan rendah** '
                                                                                                                'bawah 40.',
 'These are demonstration grouping rules, not calibrated probabilities or proven campaign thresholds.': 'Ini ialah panduan demonstrasi. '
                                                                                                        'Skor bukan kebarangkalian '
                                                                                                        'terkalibrasi dan ambang kempen '
                                                                                                        'belum disahkan.',
 'Advanced: model classification threshold': 'Lanjutan · Ambang pengelasan model',
 "Threshold for the model's yes/no churn-risk flag": 'Ambang untuk menandai risiko kehilangan pelanggan',
 "This only changes the model's yes/no classification when you NEXT run customer predictions. It does not change the three priority groups or calibrate risk scores.": 'Perubahan '
                                                                                                                                                                       'hanya '
                                                                                                                                                                       'digunakan '
                                                                                                                                                                       'pada '
                                                                                                                                                                       'ramalan '
                                                                                                                                                                       'seterusnya. '
                                                                                                                                                                       'Kumpulan '
                                                                                                                                                                       'keutamaan '
                                                                                                                                                                       'dan '
                                                                                                                                                                       'penentukuran '
                                                                                                                                                                       'skor '
                                                                                                                                                                       'kekal '
                                                                                                                                                                       'sama.',
 'Technical input requirements': 'Keperluan input teknikal',
 'Prepared activity features required: ': 'Bilangan ciri aktiviti diperlukan: ',
 'Clear analysed customers': 'Kosongkan analisis pelanggan',
 'About your privacy:': 'Privasi anda',
 'This research prototype processes files in your running Streamlit session. Do not upload private customer information to public demos, and do not commit customer files to GitHub.': 'Fail '
                                                                                                                                                                                       'diproses '
                                                                                                                                                                                       'dalam '
                                                                                                                                                                                       'sesi '
                                                                                                                                                                                       'Streamlit '
                                                                                                                                                                                       'ini. '
                                                                                                                                                                                       'Jangan '
                                                                                                                                                                                       'muat '
                                                                                                                                                                                       'naik '
                                                                                                                                                                                       'data '
                                                                                                                                                                                       'peribadi '
                                                                                                                                                                                       'ke '
                                                                                                                                                                                       'demo '
                                                                                                                                                                                       'awam '
                                                                                                                                                                                       'atau '
                                                                                                                                                                                       'simpan '
                                                                                                                                                                                       'fail '
                                                                                                                                                                                       'pelanggan '
                                                                                                                                                                                       'di '
                                                                                                                                                                                       'GitHub.',
 'CHURNIQ · UiTM research prototype · No customer outreach is automated · Scores are uncalibrated model estimates · Results are not proof of causation': 'CHURNIQ '
                                                                                                                                                         '· '
                                                                                                                                                         'Prototaip '
                                                                                                                                                         'kajian '
                                                                                                                                                         'UiTM '
                                                                                                                                                         '· '
                                                                                                                                                         'Tiada '
                                                                                                                                                         'mesej '
                                                                                                                                                         'automatik '
                                                                                                                                                         '· '
                                                                                                                                                         'Skor '
                                                                                                                                                         'model '
                                                                                                                                                         'belum '
                                                                                                                                                         'ditentukur '
                                                                                                                                                         '· '
                                                                                                                                                         'Keputusan '
                                                                                                                                                         'tidak '
                                                                                                                                                         'membuktikan '
                                                                                                                                                         'sebab '
                                                                                                                                                         'dan '
                                                                                                                                                         'akibat',
 'The saved prediction model could not be opened: {0}': 'Gagal membuka model ramalan: {0}',
 '**Flagged** means the score reached {0} out of 100 in this analysis.': '**Ditandai** bermaksud skor mencapai {0} daripada 100 dalam '
                                                                         'analisis ini.',
 'This file is missing {0} customer-behaviour fields required by the current model. A simple order export is not supported yet. Please use the prepared REES46 example or the same feature format used in training.': 'Fail '
                                                                                                                                                                                                                      'ini '
                                                                                                                                                                                                                      'kekurangan '
                                                                                                                                                                                                                      '{0} '
                                                                                                                                                                                                                      'medan '
                                                                                                                                                                                                                      'aktiviti '
                                                                                                                                                                                                                      'yang '
                                                                                                                                                                                                                      'diperlukan. '
                                                                                                                                                                                                                      'Gunakan '
                                                                                                                                                                                                                      'contoh '
                                                                                                                                                                                                                      'REES46 '
                                                                                                                                                                                                                      'atau '
                                                                                                                                                                                                                      'fail '
                                                                                                                                                                                                                      'dengan '
                                                                                                                                                                                                                      'format '
                                                                                                                                                                                                                      'latihan '
                                                                                                                                                                                                                      'yang '
                                                                                                                                                                                                                      'sama.',
 'Unable to analyse this file: {0}': 'Gagal menganalisis fail: {0}',
 'Could not read the example: {0}': 'Gagal membaca contoh: {0}',
 'Historical data unavailable: {0}': 'Data sejarah tidak tersedia: {0}',
 '{0} records · {1}': '{0} rekod · {1}',
 'Predicted churn is the share of records scoring at least {0}/100. Actual churn may differ.': 'Peratus ramalan kehilangan merujuk kepada '
                                                                                               'rekod dengan skor sekurang-kurangnya '
                                                                                               '{0}/100. Kadar sebenar mungkin berbeza.',
 '{0} high-risk records · Check delivery and support issues before offering an incentive.': '{0} rekod berisiko tinggi · Semak masalah '
                                                                                            'penghantaran dan khidmat pelanggan sebelum '
                                                                                            'menawarkan insentif.',
 '**{0} records labelled as churn** in the historical data. Check for later purchases before a win-back campaign.': '**{0} rekod berlabel '
                                                                                                                    'kehilangan '
                                                                                                                    'pelanggan** dalam '
                                                                                                                    'data sejarah. Semak '
                                                                                                                    'pembelian seterusnya '
                                                                                                                    'sebelum menghubungi '
                                                                                                                    'pelanggan semula.',
 'File: **{0}** · {1} transaction rows': 'Fail: **{0}** · {1} baris transaksi',
 'Unable to read or analyse this orders file: {0}': 'Gagal membaca atau menganalisis pesanan: {0}',
 'Source: {0} · As of {1} · Recent activity means an order within {2} days': 'Sumber: {0} · Sehingga {1} · Tempoh aktiviti terkini ialah '
                                                                             '{2} hari',
 'No order in {0}+ days': 'Tiada pesanan selama {0} hari atau lebih',
 'Training-readiness check could not be completed: {0}': 'Semakan kesediaan latihan gagal: {0}',
 '{0} {1}': '{0} {1}',
 'Examples with no order in the following four weeks: {0}. Examples with an order: {1}.': 'Contoh tanpa pesanan dalam empat minggu '
                                                                                          'berikutnya: {0}. Contoh dengan pesanan: {1}.',
 'File ready: **{0} customer records**.': 'Fail sedia: **{0} rekod pelanggan**.',
 '{0} required activity fields are missing.': '{0} medan aktiviti wajib tiada.',
 'Could not read the customer file: {0}': 'Gagal membaca fail pelanggan: {0}',
 '{0} · Showing the top {1} of {2} records': '{0} · Memaparkan {1} daripada {2} rekod',
 '{0} matching customer records': '{0} rekod sepadan',
 'All {0} records · {1} customer IDs. Each record has equal weight.': 'Semua {0} rekod · {1} ID pelanggan. Setiap rekod diberi pemberat '
                                                                      'yang sama.',
 'Could not compute global SHAP values: {0}': 'Gagal mengira SHAP global: {0}',
 'Could not explain this prediction: {0}': 'Gagal menerangkan ramalan: {0}',
 'Selected record · {0} · {1}': 'Rekod dipilih · {0} · {1}',
 '{0} high-priority and {1} medium-priority records to review.': '{0} rekod keutamaan tinggi dan {1} rekod keutamaan sederhana untuk '
                                                                 'disemak.',
 '{0} records · {1} customer IDs': '{0} rekod · {1} ID pelanggan',
 '**{0}:** {1}': '**{0}:** {1}',
 'Saved test results · {0} · independent of your upload': 'Keputusan ujian tersimpan · {0} · bebas daripada fail dimuat naik',
 '{0} training customers · {1} calibration customers · {2} evaluation customers (all distinct)': '{0} pelanggan latihan · {1} pelanggan '
                                                                                                 'penentukuran · {2} pelanggan penilaian '
                                                                                                 '(semuanya berbeza)',
 'Calibration report could not be shown: {0}': 'Gagal memaparkan laporan penentukuran: {0}',
 'Training pool: {0} records from earlier periods. Newer evaluation period: {1} records.': 'Set latihan: {0} rekod tempoh terdahulu. '
                                                                                           'Penilaian terkini: {1} rekod.',
 'Temporal report could not be shown: {0}': 'Gagal memaparkan laporan masa: {0}',
 'Prepared activity features required: {0}': 'Bilangan ciri aktiviti diperlukan: {0}',
 'Data & predictions': 'Data dan ramalan',
 'Customers': 'Pelanggan',
 'Local SHAP': 'SHAP individu',
 'Global SHAP': 'SHAP global',
 'Marketing actions': 'Pemasaran',
 'Settings': 'Tetapan',
 'Campaign planner': 'Perancang kempen',
 'REES46 · latest historical period': 'REES46 · tempoh sejarah terkini',
 'REES46 · all historical periods': 'REES46 · semua tempoh',
 'REES46 historical example': 'Contoh sejarah REES46',
 'Predicted churn': 'Ramalan kehilangan',
 'Needs attention': 'Perlu perhatian',
 'Monitor': 'Pantau',
 'Average score': 'Skor purata',
 'Scores of 70 or more': 'Skor 70 ke atas',
 '40 to below 70': '40 hingga bawah 70',
 'Out of 100': 'Daripada 100',
 'Customer ID': 'ID pelanggan',
 'Priority': 'Keutamaan',
 'Risk score': 'Skor risiko',
 'Churn flag': 'Tanda risiko',
 'Flagged': 'Ditandai',
 'Not flagged': 'Tidak ditandai',
 'Keep an eye on': 'Pantau',
 'Lower priority': 'Keutamaan rendah',
 'Suggested next step': 'Cadangan tindakan',
 'Period': 'Tempoh',
 'Historical outcome': 'Hasil sejarah',
 'Churn': 'Kehilangan',
 'No churn': 'Kekal',
 'Review customers at risk': 'Semak pelanggan berisiko',
 'Check recent orders, shopping visits and support issues before acting.': 'Semak pesanan, lawatan dan isu sokongan sebelum bertindak.',
 'Offer helpful support': 'Tawarkan bantuan',
 'Fix service problems and consider a useful reminder when allowed.': 'Selesaikan masalah perkhidmatan dan hantar peringatan dengan izin.',
 'Test relevant offers': 'Uji tawaran yang sesuai',
 'Try suitable updates or small offers for consenting customers. Measure the results.': 'Uji tawaran kecil dengan izin pelanggan dan ukur '
                                                                                        'hasilnya.',
 'Keep learning': 'Nilai keberkesanan',
 'Track future purchases and compare outcomes before claiming an action worked.': 'Pantau pembelian dan bandingkan hasil sebelum membuat '
                                                                                  'kesimpulan.',
 'High risk': 'Risiko tinggi',
 'Medium risk': 'Risiko sederhana',
 'Lower risk': 'Risiko rendah',
 'Model flagged': 'Ditandai model',
 'All records': 'Semua rekod',
 'Historical churn': 'Kehilangan direkodkan',
 'Needs attention and monitor': 'Perlu perhatian dan pantau',
 'Shopping signal': 'Faktor pembelian',
 'Effect on score': 'Kesan pada skor',
 'Pushed risk estimate up': 'Menaikkan skor',
 'Pushed risk estimate down': 'Menurunkan skor',
 'Little effect on this estimate': 'Kesan kecil',
 'Average influence (model units)': 'Purata pengaruh (unit model)',
 'Raised estimated risk': 'Risiko meningkat',
 'Lowered estimated risk': 'Risiko menurun',
 'Influence on model score (not probability points)': 'Pengaruh pada skor model (bukan mata kebarangkalian)',
 'Each row is an individual order': 'Setiap baris ialah satu pesanan',
 'Ignore order amounts': 'Abaikan nilai pesanan',
 'Order total (may repeat for each item)': 'Jumlah pesanan (mungkin berulang bagi setiap item)',
 'One amount per line item (add together)': 'Nilai setiap item (jumlahkan)',
 'Use automatic record numbers': 'Gunakan nombor rekod automatik',
 'Recent shopping visits': 'Lawatan terkini',
 'Average purchase frequency': 'Purata kekerapan pembelian',
 'Changes in purchase frequency': 'Perubahan kekerapan pembelian',
 'Recent purchasing activity': 'Pembelian terkini',
 'Average monthly shopping visits': 'Purata lawatan bulanan',
 'Shopping visits in the latest month': 'Lawatan pada bulan terkini',
 'Shopping visits in the previous month': 'Lawatan pada bulan sebelumnya',
 'Previous purchasing activity': 'Aktiviti pembelian terdahulu',
 'Average shopping sessions': 'Purata sesi membeli-belah',
 'Changes in shopping sessions': 'Perubahan sesi membeli-belah',
 'Calendar timing of visits': 'Tarikh lawatan',
 'Shopping visits': 'Lawatan ke kedai',
 'Purchase history': 'Sejarah pembelian',
 'Customer spending': 'Perbelanjaan pelanggan',
 'Shopping cart activity': 'Aktiviti troli',
 'Product browsing': 'Pelayaran produk',
 'Products viewed': 'Produk dilihat',
 'Product categories explored': 'Kategori produk dilihat',
 'Store interactions': 'Interaksi kedai',
 'Time since last activity': 'Masa sejak aktiviti terakhir',
 'Shopping frequency': 'Kekerapan membeli-belah',
 'Typical time since a shopping visit': 'Tempoh biasa sejak lawatan',
 'Typical time since a purchase': 'Tempoh biasa sejak pembelian',
 'Total purchases recorded': 'Jumlah pembelian',
 'Typical number of monthly visits': 'Bilangan biasa lawatan bulanan',
 'Amount spent with the store': 'Jumlah perbelanjaan di kedai',
 'Previous purchase value': 'Nilai pembelian lalu',
 'Monthly shopping visits': 'Lawatan bulanan',
 'Risk score distribution': 'Taburan skor risiko',
 'Records per 5 points · Peak': 'Rekod setiap 5 mata · Maksimum',
 'Monitor from 40 · Needs attention from 70': 'Pantau mulai 40 · Perlu perhatian mulai 70',
 'records': 'rekod',
 'Score / 100': 'Skor / 100',
 'Raises': 'Naik',
 'Lowers': 'Turun',
 'Neutral': 'Neutral',
 'Check recent visits. If interest has slowed, send one relevant product update with consent. Track purchases after updates.': 'Semak '
                                                                                                                               'lawatan '
                                                                                                                               'terkini. '
                                                                                                                               'Jika minat '
                                                                                                                               'berkurang, '
                                                                                                                               'kongsikan '
                                                                                                                               'satu kemas '
                                                                                                                               'kini '
                                                                                                                               'produk '
                                                                                                                               'dengan '
                                                                                                                               'izin dan '
                                                                                                                               'pantau '
                                                                                                                               'pembelian.',
 'Check delivery issues and open support tickets first. Resolve problems before offering a reminder with consent.': 'Semak penghantaran '
                                                                                                                    'dan aduan terbuka. '
                                                                                                                    'Selesaikan masalah '
                                                                                                                    'dahulu sebelum '
                                                                                                                    'menghantar peringatan '
                                                                                                                    'dengan izin.',
 'Continue good service and monitor for changes.': 'Kekalkan perkhidmatan yang baik dan pantau perubahan.',
 'Check whether they have already returned. If still inactive and opted in, send one welcome-back message based on past interests. Track repeat purchases and opt-outs.': 'Semak '
                                                                                                                                                                          'sama '
                                                                                                                                                                          'ada '
                                                                                                                                                                          'pelanggan '
                                                                                                                                                                          'telah '
                                                                                                                                                                          'kembali. '
                                                                                                                                                                          'Jika '
                                                                                                                                                                          'masih '
                                                                                                                                                                          'tidak '
                                                                                                                                                                          'aktif '
                                                                                                                                                                          'dan '
                                                                                                                                                                          'bersetuju '
                                                                                                                                                                          'dihubungi, '
                                                                                                                                                                          'hantar '
                                                                                                                                                                          'satu '
                                                                                                                                                                          'mesej '
                                                                                                                                                                          'alu-aluan '
                                                                                                                                                                          'berdasarkan '
                                                                                                                                                                          'minat '
                                                                                                                                                                          'lalu. '
                                                                                                                                                                          'Pantau '
                                                                                                                                                                          'pembelian '
                                                                                                                                                                          'semula '
                                                                                                                                                                          'dan '
                                                                                                                                                                          'permintaan '
                                                                                                                                                                          'berhenti '
                                                                                                                                                                          'langganan.'}


MS.update({'Check previous spending patterns and order values.': 'Semak corak perbelanjaan dan nilai pesanan terdahulu.',
 "Check the customer's recent orders and whether their buying pattern has changed.": 'Semak pesanan terkini dan perubahan corak pembelian.',
 'Look at the product categories they usually explore.': 'Semak kategori produk yang biasa diterokai.',
 'Review basket activity and whether a shopping journey was left unfinished.': 'Semak sama ada terdapat item dalam troli yang belum '
                                                                               'dibeli.',
 'Review recent orders, visits and customer-service history before deciding on a follow-up.': 'Semak pesanan, lawatan dan sejarah '
                                                                                              'perkhidmatan sebelum memilih tindakan.',
 'Review recent product browsing and whether displayed items remain relevant.': 'Semak sama ada produk yang dipaparkan masih sesuai.',
 'Review recent shopping visits and whether browsing activity has changed.': 'Semak lawatan terkini dan perubahan tingkah laku pelayaran.',
 "Review the customer's recent interactions with the online store.": 'Semak interaksi terkini dengan kedai dalam talian.',
 'Review which products the customer browsed and whether their interests have shifted.': 'Semak produk yang dilihat dan perubahan minat '
                                                                                         'pelanggan.'})


def translate(text):
    if st.session_state.get("language") != "Bahasa Melayu":
        return text
    return MS.get(text, text)


def table(frame):
    if st.session_state.get("language") != "Bahasa Melayu":
        return frame
    output = frame.copy()
    for col in ("Priority", "Churn flag", "Historical outcome", "Suggested next step", "Effect on score"):
        if col in output:
            output[col] = output[col].map(lambda value: MS.get(value, value))
    return output.rename(columns=MS)
