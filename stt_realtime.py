import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import time
import queue
import numpy as np
import sounddevice as sd
from stt import STTModel, STTConfig, STTWorker, rms, clamp, compute_thresholds

# ================== AYARLAR ==================
SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_MS = 200

PREVIEW_SEC = 2.5
WINDOW_SEC = 30.0  # Artırıldı: çok uzun konuşmalar için (10.0 -> 30.0)
SILENCE_SEC = 2.0  # Azaltıldı: daha hızlı yanıt için
MIN_SILENCE_SEC = 1.5  # Minimum sessizlik süresi
MAX_SILENCE_SEC = 4.0  # Maksimum sessizlik süresi (uzun duraklamalar için)

ENERGY_WINDOW_SEC = 1.0
CALIB_SEC = 2.0

PREVIEW_INTERVAL_SEC = 0.8  # Preview'i her 0.8 saniyede bir çalıştır

# State debounce (çok sık state değişimini önlemek için)
TALK_DEBOUNCE_CHUNKS = 3  # 3 chunk üst üste TALK_TH üstünde olmalı
SILENCE_DEBOUNCE_CHUNKS = 5  # 5 chunk üst üste SIL_TH altında olmalı

# ===== Adaptive noise floor =====
NOISE_ADAPT_ALPHA = 0.01   # 0.005–0.02 arası denenir (küçük = daha yavaş, daha stabil)
SIL_MULT = 1.8             # noise_floor * SIL_MULT
TALK_MULT = 3.5            # noise_floor * TALK_MULT

# Clamp'ler (mikrofona göre güvenli aralık)
SIL_MIN, SIL_MAX = 0.006, 0.025
TALK_MIN, TALK_MAX = 0.015, 0.045
TALK_OVER_SIL = 1.5        # TALK_TH en az SIL_TH * 1.5 olsun

# STT modelini başlat
stt_config = STTConfig()
stt_model = STTModel(stt_config)

stt_worker = STTWorker(stt_model, sample_rate=SAMPLE_RATE)
stt_worker.start()
audio_q = queue.Queue()

def audio_callback(indata, frames, time_info, status):
    if status:
        print(status, flush=True)
    audio_q.put(indata.copy().reshape(-1))

def main():
    chunk_frames = int(SAMPLE_RATE * CHUNK_MS / 1000)
    preview_frames = int(SAMPLE_RATE * PREVIEW_SEC)
    window_frames = int(SAMPLE_RATE * WINDOW_SEC)

    energy_max = int(ENERGY_WINDOW_SEC * 1000 / CHUNK_MS)
    calib_chunks = int(CALIB_SEC * 1000 / CHUNK_MS)

    preview_buf = np.zeros(preview_frames, dtype=np.float32)
    final_buf = np.zeros(window_frames, dtype=np.float32)
    energy_hist = []

    speaking = False
    silence_start = None
    talk_start = None  # Konuşma başlangıç zamanı
    last_preview_time = 0  # Son preview zamanı
    consecutive_talk_chunks = 0  # Ardışık konuşma chunk sayısı (debounce için)
    consecutive_silence_chunks = 0  # Ardışık sessizlik chunk sayısı (debounce için)
    talk_chunk_count = 0  # Konuşma süresince eklenen chunk sayısı
    final_buf_write_pos = 0  # Final buffer'a yazma pozisyonu (konuşma sırasında)

    # ====== Kalibrasyon ======
    noise_samples = []
    print(f"🎙️ Başlangıç kalibrasyonu: {CALIB_SEC:.1f}s sessiz kal...\n")

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
        blocksize=chunk_frames,
        callback=audio_callback,
    ):
        while len(noise_samples) < calib_chunks:
            chunk = audio_q.get()
            noise_samples.append(rms(chunk))

        noise_floor = float(np.median(noise_samples))
        SIL_TH, TALK_TH = compute_thresholds(
            noise_floor,
            sil_mult=SIL_MULT,
            talk_mult=TALK_MULT,
            sil_min=SIL_MIN,
            sil_max=SIL_MAX,
            talk_min=TALK_MIN,
            talk_max=TALK_MAX,
            talk_over_sil=TALK_OVER_SIL
        )

        print(f"[calib] noise_floor={noise_floor:.5f}  SIL_TH={SIL_TH:.5f}  TALK_TH={TALK_TH:.5f}\n")
        print("🎙️ Preview (konuşurken) + Final (sessizlikte) + Adaptive noise floor\n")

        last_state = "IDLE"
        last_print = time.time()

        while True:
            try:
                chunk = audio_q.get(timeout=0.2)
            except queue.Empty:
                continue

            n = len(chunk)
            preview_buf = np.roll(preview_buf, -n); preview_buf[-n:] = chunk
            
            # Final buffer: konuşma sırasında roll etme, sadece ekle
            # Konuşma yokken roll et (sürekli güncelle)
            if not speaking:
                final_buf = np.roll(final_buf, -n); final_buf[-n:] = chunk
            else:
                # Konuşma sırasında: buffer'a yazma pozisyonuna ekle
                if final_buf_write_pos + n <= len(final_buf):
                    final_buf[final_buf_write_pos:final_buf_write_pos+n] = chunk
                    final_buf_write_pos += n
                else:
                    # Buffer dolu, baştan itibaren kaydır ve ekle
                    shift_amount = final_buf_write_pos + n - len(final_buf)
                    final_buf[:-shift_amount] = final_buf[shift_amount:]
                    final_buf[-n:] = chunk
                    final_buf_write_pos = len(final_buf) - n

            e = rms(chunk)
            energy_hist.append(e)
            energy_hist = energy_hist[-energy_max:]
            avg_e = float(np.mean(energy_hist))

            # ================== ADAPTIVE NOISE FLOOR ==================
            # Konuşma yokken ve "sessizlik bandında" iken noise_floor'u yavaşça güncelle
            # (Konuşma varken drift olmasın diye kilitli)
            if (not speaking) and (avg_e < SIL_TH):
                noise_floor = (1.0 - NOISE_ADAPT_ALPHA) * noise_floor + NOISE_ADAPT_ALPHA * avg_e
                SIL_TH, TALK_TH = compute_thresholds(
                    noise_floor,
                    sil_mult=SIL_MULT,
                    talk_mult=TALK_MULT,
                    sil_min=SIL_MIN,
                    sil_max=SIL_MAX,
                    talk_min=TALK_MIN,
                    talk_max=TALK_MAX,
                    talk_over_sil=TALK_OVER_SIL
                )

            # Debug: arada bir eşikleri yaz (spam olmasın diye 2 sn’de bir)
            if time.time() - last_print > 2.0:
                print(f"[thr] noise_floor={noise_floor:.5f} SIL={SIL_TH:.5f} TALK={TALK_TH:.5f} avg={avg_e:.5f}", flush=True)
                last_print = time.time()

            # ================== STATE DEBOUNCE ==================
            # Çok sık state değişimini önlemek için debounce
            if avg_e > TALK_TH:
                consecutive_talk_chunks += 1
                consecutive_silence_chunks = 0
            elif avg_e < SIL_TH:
                consecutive_silence_chunks += 1
                consecutive_talk_chunks = 0
            else:
                # Arada kalan bölge: her iki sayaç da sıfırlanır
                consecutive_talk_chunks = max(0, consecutive_talk_chunks - 1)
                consecutive_silence_chunks = max(0, consecutive_silence_chunks - 1)

            # ---- State debug ----
            state = "IDLE"
            is_talking = consecutive_talk_chunks >= TALK_DEBOUNCE_CHUNKS
            is_silent = consecutive_silence_chunks >= SILENCE_DEBOUNCE_CHUNKS
            
            if is_talking:
                state = "LISTENING"
            elif speaking and is_silent:
                state = "WAIT_SILENCE"

            if state != last_state:
                print(f"[state] {last_state} -> {state}  (avg={avg_e:.5f})", flush=True)
                last_state = state

            # ================== TALKING ==================
            if is_talking:
                # Konuşma yeni başladıysa, final buffer'ı sıfırla ve aktif et
                if not speaking:
                    # Final buffer'ı sıfırla ve son 1 saniyeyi geriye al (konuşma başlangıcını kaçırmamak için)
                    lookback_frames = int(SAMPLE_RATE * 1.0)
                    lookback_data = final_buf[-lookback_frames:].copy() if len(final_buf) >= lookback_frames else final_buf.copy()
                    
                    # Buffer'ları sıfırla
                    final_buf[:] = 0
                    preview_buf[:] = 0
                    
                    # Lookback verisini başa ekle
                    final_buf[:len(lookback_data)] = lookback_data
                    final_buf_write_pos = len(lookback_data)  # Yazma pozisyonunu ayarla
                    
                    talk_start = time.time()
                    last_preview_time = time.time()
                    talk_chunk_count = len(lookback_data) // chunk_frames  # Lookback chunk sayısı
                    print(f"[state] Konuşma başladı - final_buf sıfırlandı, lookback={len(lookback_data)/SAMPLE_RATE:.2f}s, write_pos={final_buf_write_pos}", flush=True)
                
                speaking = True
                silence_start = None
                talk_chunk_count += 1  # Her chunk'ta artır

                # Preview'i belirli aralıklarla çalıştır (her chunk'ta değil)
                current_time = time.time()
                if current_time - last_preview_time >= PREVIEW_INTERVAL_SEC:
                    # Sadece son PREVIEW_SEC kadar veriyi kullan
                    preview_data = preview_buf.copy()
                    text = stt_model.transcribe(preview_data, vad=True)
                    if text:
                        print("[preview]", text, flush=True)
                    last_preview_time = current_time

            # ================== SILENCE ==================
            elif speaking and is_silent:
                if silence_start is None:
                    silence_start = time.time()
                else:
                    # Dinamik sessizlik süresi: konuşma süresine göre ayarla
                    talk_duration = time.time() - talk_start if talk_start else 0
                    
                    # Kısa konuşmalar için daha kısa sessizlik, uzun konuşmalar için daha uzun
                    if talk_duration < 2.0:
                        dynamic_silence = MIN_SILENCE_SEC
                    elif talk_duration > 8.0:
                        dynamic_silence = MAX_SILENCE_SEC
                    else:
                        # Lineer interpolasyon
                        dynamic_silence = MIN_SILENCE_SEC + (MAX_SILENCE_SEC - MIN_SILENCE_SEC) * (talk_duration - 2.0) / 6.0
                    
                    silence_duration = time.time() - silence_start
                    
                    if silence_duration >= dynamic_silence:
                        print(f"\n[FINAL] (konuşma: {talk_duration:.1f}s, sessizlik: {silence_duration:.1f}s)", flush=True)
                        
                        # Final buffer'dan konuşma verisini al
                        # final_buf_write_pos'a kadar olan kısmı al (konuşma verisi)
                        final_data = final_buf[:final_buf_write_pos].copy()
                        
                        # En az 0.5 saniye veri olmalı
                        min_frames = int(SAMPLE_RATE * 0.5)
                        
                        if len(final_data) >= min_frames:
                            # Maksimum 30 saniye al (güvenlik için)
                            max_frames = int(SAMPLE_RATE * 30.0)
                            if len(final_data) > max_frames:
                                final_data = final_data[-max_frames:]  # Son kısmı al
                            
                            print(f"[debug] final_data uzunluğu: {len(final_data)/SAMPLE_RATE:.2f}s (write_pos: {final_buf_write_pos})", flush=True)
                            
                            stt_worker.submit(
                                final_data,
                                meta={
                                    "talk_duration": talk_duration,
                                    "timestamp": time.time()
                                }
                            )

                            print("[main] FINAL worker'a gönderildi\n", flush=True)


                        else:
                            print(f"(buffer çok kısa: {len(final_data)/SAMPLE_RATE:.2f}s, metin algılanmadı)\n", flush=True)

                        # reset
                        preview_buf[:] = 0
                        final_buf[:] = 0
                        energy_hist.clear()
                        speaking = False
                        silence_start = None
                        talk_start = None
                        last_preview_time = 0
                        talk_chunk_count = 0
                        final_buf_write_pos = 0
                        consecutive_talk_chunks = 0
                        consecutive_silence_chunks = 0
                        last_state = "IDLE"

            else:
                # arada kalınan bölge: hiçbir şey yapma
                pass

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n🛑 Durduruldu.")
        stt_worker.stop()
