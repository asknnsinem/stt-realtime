"""
STT (Speech-to-Text) Modülü
Whisper modeli ve yardımcı fonksiyonları içerir.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import queue
import threading
import time
import numpy as np
from faster_whisper import WhisperModel
import noisereduce as nr


# ================== AYARLAR ==================
class STTConfig:
    """STT yapılandırma ayarları"""
    MODEL_SIZE = "small"
    LANG = "tr"
    DEVICE = "cuda"
    COMPUTE = "int8_float16"
    
    # VAD parametreleri
    VAD_MIN_SILENCE_MS = 800
    VAD_THRESHOLD = 0.3
    VAD_MIN_SPEECH_MS = 100
    
    # STT parametreleri
    BEAM_SIZE = 3
    TEMPERATURE = 0.0
    
    # Noise reduction
    NOISE_REDUCE_PROP = 0.9
    NOISE_REDUCE_STATIONARY = False


class STTModel:
    """STT model sınıfı"""
    
    def __init__(self, config: STTConfig = None):
        """
        STT modelini başlatır.
        
        Args:
            config: STTConfig nesnesi. None ise varsayılan ayarlar kullanılır.
        """
        self.config = config or STTConfig()
        print(f"[STT] Model yükleniyor... Device={self.config.DEVICE}, Size={self.config.MODEL_SIZE}")
        self.model = WhisperModel(
            self.config.MODEL_SIZE,
            device=self.config.DEVICE,
            compute_type=self.config.COMPUTE
        )
        print(f"[STT] Model yüklendi.")
    
    def transcribe(self, audio: np.ndarray, vad: bool = True) -> str:
        """
        Ses verisini metne çevirir.
        
        Args:
            audio: Ses verisi (numpy array, float32)
            vad: VAD (Voice Activity Detection) kullanılsın mı?
        
        Returns:
            Transkript edilmiş metin
        """
        segments, _ = self.model.transcribe(
            audio,
            language=self.config.LANG,
            vad_filter=vad,
            vad_parameters=dict(
                min_silence_duration_ms=self.config.VAD_MIN_SILENCE_MS,
                threshold=self.config.VAD_THRESHOLD,
                min_speech_duration_ms=self.config.VAD_MIN_SPEECH_MS
            ),
            beam_size=self.config.BEAM_SIZE,
            temperature=self.config.TEMPERATURE
        )
        return " ".join(s.text.strip() for s in segments).strip()
    
    def denoise(self, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        """
        Ses verisinden gürültüyü azaltır.
        
        Args:
            audio: Ses verisi (numpy array)
            sr: Sample rate (varsayılan: 16000)
        
        Returns:
            Gürültü azaltılmış ses verisi
        """
        return nr.reduce_noise(
            y=audio,
            sr=sr,
            prop_decrease=self.config.NOISE_REDUCE_PROP,
            stationary=self.config.NOISE_REDUCE_STATIONARY
        )


# ================== YARDIMCI FONKSİYONLAR ==================

def rms(x: np.ndarray) -> float:
    """
    RMS (Root Mean Square) enerji hesaplar.
    
    Args:
        x: Ses verisi (numpy array)
    
    Returns:
        RMS değeri
    """
    return float(np.sqrt(np.mean(x * x)))


def clamp(v: float, lo: float, hi: float) -> float:
    """
    Değeri belirli aralıkta tutar.
    
    Args:
        v: Değer
        lo: Minimum değer
        hi: Maksimum değer
    
    Returns:
        Clamp edilmiş değer
    """
    return max(lo, min(hi, v))


def compute_thresholds(
    noise_floor: float,
    sil_mult: float = 1.8,
    talk_mult: float = 3.5,
    sil_min: float = 0.006,
    sil_max: float = 0.025,
    talk_min: float = 0.015,
    talk_max: float = 0.045,
    talk_over_sil: float = 1.5
) -> tuple[float, float]:
    """
    Sessizlik ve konuşma eşiklerini hesaplar.
    
    Args:
        noise_floor: Gürültü seviyesi
        sil_mult: Sessizlik çarpanı
        talk_mult: Konuşma çarpanı
        sil_min: Minimum sessizlik eşiği
        sil_max: Maksimum sessizlik eşiği
        talk_min: Minimum konuşma eşiği
        talk_max: Maksimum konuşma eşiği
        talk_over_sil: Konuşma eşiğinin sessizlik eşiğinin üzerinde olması gereken çarpan
    
    Returns:
        (sil_threshold, talk_threshold) tuple
    """
    sil = clamp(noise_floor * sil_mult, sil_min, sil_max)
    talk = clamp(noise_floor * talk_mult, talk_min, talk_max)
    talk = max(talk, sil * talk_over_sil)
    return sil, talk


# ================== VARSayılan Model Instance ==================
# Geriye dönük uyumluluk için
_default_model = None

def get_default_model() -> STTModel:
    """Varsayılan STT modelini döndürür (singleton pattern)"""
    global _default_model
    if _default_model is None:
        _default_model = STTModel()
    return _default_model

class STTWorker:
    """
    FINAL STT işlemlerini ayrı thread’de yapan worker
    """

    def __init__(self, stt_model: STTModel, sample_rate: int = 16000):
        self.stt_model = stt_model
        self.sample_rate = sample_rate
        self.queue = queue.Queue(maxsize=3)
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        print("[STTWorker] başlatıldı")
        self.thread.start()

    def stop(self):
        self.queue.put(None)
        self.queue.join()
        self.thread.join(timeout=2.0)


    def submit(self, audio: np.ndarray, meta: dict | None = None):
        try:
            self.queue.put_nowait((audio, meta))
        except queue.Full:
            print("[STTWorker] queue dolu → FINAL drop edildi", flush=True)

    def _run(self):
        print("[STTWorker] hazır")
        while True:
            item = self.queue.get()

            if item is None:
                self.queue.task_done()
                break

            audio, meta = item
            dur = len(audio) / self.sample_rate
            print(f"[STTWorker] FINAL alındı ({dur:.1f}s)")

            try:
                clean = self.stt_model.denoise(audio, self.sample_rate)

                text = self.stt_model.transcribe(clean, vad=True)
                if not text:
                    text = self.stt_model.transcribe(clean, vad=False)

                if text:
                    print("\n[FINAL RESULT]")
                    print(text, "\n", flush=True)
                else:
                    print("\n[FINAL RESULT] (metin algılanmadı)\n", flush=True)

            except Exception as e:
                print(f"[STTWorker] HATA: {e}", flush=True)

            finally:
                self.queue.task_done()
