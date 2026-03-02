import os
import librosa
from tkinter import messagebox, filedialog


def incarca_audio_GUI():
    filename = filedialog.askopenfilename(
        title="Selecteaza fisier audio",
        filetypes=[("Audio files", "*.wav *.mp3 *.flac *.ogg")]
    )

    if not filename:
        return None, None, None

    if not os.path.isfile(filename):
        messagebox.showerror("Eroare", "Fisierul nu exista!")
        return None, None, None

    try:
        waveform, sample_rate = librosa.load(filename, sr=None)
        durata_sec = len(waveform) / sample_rate
        minute = int(durata_sec // 60)
        secunde = int(durata_sec % 60)

        return filename, waveform, sample_rate

    except Exception as e:
        messagebox.showerror("Eroare", f"Eroare la incarcarea fisierului: {e}")
        return None, None, None
