Dataset pada kompetisi ini terdiri dari pasangan judul dan isi berita yang diklasifikasikan ke dalam dua kategori berikut:

Sesuai (1): Informasi utama yang disampaikan dalam judul didukung dan dibahas dalam isi berita.
Tidak Sesuai (0): Informasi utama dalam judul tidak didukung oleh isi berita, merujuk pada peristiwa yang berbeda, atau memiliki perbedaan konteks yang mengubah makna berita.
Setiap pasangan dapat memiliki variasi dari segi topik, tokoh, lokasi, angka, waktu, dan konteks peristiwa. Beberapa judul dan isi juga dapat mengandung kata-kata yang serupa meskipun sebenarnya membahas informasi yang berbeda.

Dataset terdiri dari beberapa kolom berikut:

id: Identitas unik untuk setiap pasangan judul dan isi berita.
title: Judul berita yang akan dinilai kesesuaiannya dengan isi berita.
content: Isi atau badan berita yang menjadi dasar penilaian kesesuaian.
label: Target klasifikasi yang menunjukkan kesesuaian antara judul dan isi berita, dengan nilai 1 untuk Sesuai dan 0 untuk Tidak Sesuai.