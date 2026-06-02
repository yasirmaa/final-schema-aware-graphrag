import json
import random
from collections import defaultdict
import os

def create_sample_dataset(input_file, output_file, total_samples=500):
    """
    Membaca file JSONL, mengambil sampel secara acak berlapis (stratified),
    dan menyimpannya sebagai array JSON standar.
    """
    
    # 1. Validasi Input File
    if not os.path.exists(input_file):
        print(f"❌ Error: File '{input_file}' tidak ditemukan di direktori ini.")
        print("Pastikan nama file dan lokasinya sudah benar.")
        return

    # Set seed agar hasil acak selalu sama (reproducible) setiap kali dijalankan.
    random.seed(42)

    # Dictionary untuk mengelompokkan data berdasarkan kategori
    data_by_category = defaultdict(list)

    print(f"⏳ Sedang membaca file asli '{input_file}'...")
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            for line_number, line in enumerate(f, start=1):
                if line.strip(): # Abaikan baris kosong
                    try:
                        record = json.loads(line.strip())
                        category = record.get("category", "UNKNOWN")
                        data_by_category[category].append(record)
                    except json.JSONDecodeError:
                        print(f"⚠️ Peringatan: Baris {line_number} tidak valid JSON, dilewati.")
                        
    except Exception as e:
        print(f"❌ Terjadi kesalahan saat membaca file: {e}")
        return

    # 2. Ambil Kategori Teratas
    # Cari 5 kategori dengan jumlah berita terbanyak
    top_categories = sorted(data_by_category.items(), key=lambda x: len(x[1]), reverse=True)[:5]
    
    if not top_categories:
        print("❌ Error: Tidak ada data kategori yang valid ditemukan.")
        return

    samples_per_category = total_samples // len(top_categories)
    final_sample_data = []

    print(f"\n📊 Mengambil sampel {total_samples} data dari {len(top_categories)} kategori teratas:")
    for category, records in top_categories:
        # Ambil sampel acak dari kategori tersebut
        sampled_records = random.sample(records, min(samples_per_category, len(records)))
        final_sample_data.extend(sampled_records)
        print(f" - Kategori '{category}': Diambil {len(sampled_records)} (dari total {len(records)})")

    # Acak kembali urutan final agar tidak terurut berdasarkan kategori
    random.shuffle(final_sample_data)

    # 3. Simpan ke JSON Array Standar
    print(f"\n💾 Menyimpan {len(final_sample_data)} data ke '{output_file}'...")
    try:
        with open(output_file, 'w', encoding='utf-8') as out_f:
            # Gunakan format array standar JSON (bukan JSONL)
            json.dump(final_sample_data, out_f, indent=4, ensure_ascii=False)
        print("✅ Selesai! Data sampel siap digunakan untuk testing (indexer.py).")
    except Exception as e:
         print(f"❌ Terjadi kesalahan saat menyimpan file: {e}")

if __name__ == "__main__":
    # --- PENGATURAN FILE ---
    # Sesuaikan INPUT_FILE_NAME dengan nama file JSONL asli yang Anda unduh
    INPUT_FILE_NAME = "sample/News_Category_Dataset_v3.json" 
    
    # OUTPUT_FILE_NAME adalah nama file hasil ekstraksi
    OUTPUT_FILE_NAME = "sample/new-news-sample.json"
    
    # Jumlah data sampel yang ingin diambil
    TARGET_SAMPLES = 500

    create_sample_dataset(INPUT_FILE_NAME, OUTPUT_FILE_NAME, total_samples=TARGET_SAMPLES)