import tkinter as tk
from tkinter import messagebox
from AudioInput import incarca_audio_GUI
import matplotlib.pyplot as plt
import numpy as np
import librosa
import librosa.display
import joblib
import sounddevice as sd
import scipy.signal as signal
last_waveform=None
last_sample_rate=None


root = tk.Tk()
root.title("Analiza audio")
root.geometry("900x600")
root.resizable(False, False)


title_label = tk.Label(
    root,
    text="Analiza audio",
    font=("arial", "24", "bold"),
    fg="black",
    bg="white")
title_label.pack(pady=10)

def buton_incarca_audio():
    global last_waveform, last_sample_rate
    result = incarca_audio_GUI()
    if result[0] is not None:
        messagebox.showinfo(
            "INFO",
            "Fisier acceptat"
        )
        filename, y, sr = result

        last_waveform = y
        last_sample_rate = sr

        durata_sec = len(y) / sr
        minute = int(durata_sec // 60)
        secunde = int(durata_sec % 60)

        info_label.config(
            text=(
                f"Fisier incarcat cu succes!\n"
                f"Nume fisier: {filename}\n"
                f"Durata: {minute:02d}:{secunde:02d} minute"
            )
        )

    else:
        messagebox.showinfo(
            "INFO",
            "Fisier neacceptat"
        )

def buton_fft():
    if last_waveform is None or last_sample_rate is None:
        messagebox.showerror("Eroare", "Trebuie să încarci un fișier audio mai întâi!")
        return

    analiza_frecventa(last_waveform, last_sample_rate)

def analiza_frecventa(waveform, sample_rate):
    if waveform is None:
        messagebox.showerror("Eroare.Niciun fisier introdus")
        return

    plt.figure(figsize=(10, 5))
    librosa.display.waveshow(waveform, sr=sample_rate)


    plt.title("Analiza amplitudinii in timp")
    plt.xlabel("Timp (s)")
    plt.ylabel("Amplitudine")
    plt.tight_layout()
    plt.show()

def afiseaza_spectrograma(waveform, sample_rate):
    if waveform is None:
        messagebox.showerror("Eroare", "Nu a fost încărcat niciun fișier audio")
        return

    stft = librosa.stft(waveform)
    spectograma = librosa.amplitude_to_db(np.abs(stft))

    plt.figure(figsize=(10, 5))
    librosa.display.specshow(spectograma, sr=sample_rate, x_axis='time', y_axis='log')

    plt.colorbar()
    plt.title("Analiza frecventei in timp (db)")
    plt.tight_layout()
    plt.show()


def buton_spectograma():
    global last_waveform, last_sample_rate

    if last_waveform is None or last_sample_rate is None:
        messagebox.showwarning("Atenție", "Nu a fost încărcat niciun fișier audio!")
        return

    afiseaza_spectrograma(last_waveform, last_sample_rate)

def extrage_caracteristici_stabile(waveform, sr):
    y = librosa.util.normalize(waveform)

    mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)

    centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr).T, axis=0)

    rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr).T, axis=0)

    zcr = np.mean(librosa.feature.zero_crossing_rate(y).T, axis=0)

    return np.hstack([mfccs, centroid, rolloff, zcr])


def analiza_autotune_optimizata(waveform, sr):
    try:

        y_fragment = waveform[int(len(waveform)*0.2) : int(len(waveform)*0.2 + 30*sr)]
        print("Izolez vocea")
        y_vocal = izolare_vocal_avansata(y_fragment, sr)
        y_resampled = librosa.resample(y_vocal, orig_sr=sr, target_sr=22050)

        f0, voiced_flag, voiced_probs = librosa.pyin(
            y_resampled,
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C6'),
            hop_length=512
        )

        f0_clean = f0[voiced_probs > 0.85]
        f0_clean = f0_clean[~np.isnan(f0_clean)]

        midi_notes = librosa.hz_to_midi(f0_clean)
        distante = np.abs(midi_notes - np.round(midi_notes))

        scor_robot = np.mean(distante < 0.04)


        if scor_robot > 0.45:
            return f"Auto-Tune Confirmat!"
        else:
            return "Voce identificată ca fiind naturală."

    except Exception as e:
        return f"Eroare: {str(e)}"

voce_izolata_temp = None

def izolare_vocal_avansata(waveform, sr):

    S_full, phase = librosa.magphase(librosa.stft(waveform))
    S_filter = librosa.decompose.nn_filter(S_full,
                                           aggregate=np.median,
                                           metric='cosine',
                                           width=int(librosa.time_to_frames(2, sr=sr)))


    S_filter = np.minimum(S_full, S_filter)

    margin_vocal = 3.0
    mask_vocal = librosa.util.softmask(S_full - S_filter,
                                       margin_vocal * S_filter,
                                       power=2)

    S_vocal = mask_vocal * S_full

    y_vocal = librosa.istft(S_vocal * phase)

    sos = signal.butter(10, 100, 'hp', fs=sr, output='sos')
    y_vocal_final = signal.sosfilt(sos, y_vocal)

    return y_vocal_final

def buton_click_autotune():
    if last_waveform is None:
        messagebox.showwarning("Atenție", "Încarcă o melodie mai întâi!")
        return

    try:

        messagebox.showinfo("Procesare", "Analiza a început. Poate dura 10-20 secunde...")

        rezultat = analiza_autotune_optimizata(last_waveform, last_sample_rate)
        messagebox.showinfo("Rezultat Analiză", rezultat)
    except Exception as e:
        messagebox.showerror("Eroare GUI", f"Eroare la pornirea analizei: {e}")



def buton_identifica():
    if last_waveform is None:
        messagebox.showwarning("Atenție", "Încarcă un fișier mai întâi!")
        return
    try:

        model, classes, scaler = joblib.load('model_instrumente.pkl')

        y_trimmed, _ = librosa.effects.trim(last_waveform)
        feat = extrage_caracteristici_stabile(y_trimmed, last_sample_rate)


        feat_scaled = scaler.transform([feat])
        rezultat = model.predict(feat_scaled)[0]

        messagebox.showinfo("Rezultat ML", f"Instrument detectat: {rezultat.upper()}")
    except FileNotFoundError:
        messagebox.showerror("Eroare", "Rulează mai întâi train_model.py!")


def redă_audio_original():
    global last_waveform, last_sample_rate

    if last_waveform is not None and last_sample_rate is not None:
        try:

            sd.stop()
            sd.play(last_waveform, last_sample_rate)
            print("Play")
        except Exception as e:
            print(f"Eroare tehnică la redare: {e}")
    else:
        print("Aștept selectarea unui fișier audio înainte de redare.")


def opreste_audio_original():
    sd.stop()
    print("Stop")

frame_player = tk.Frame(root)
frame_player.pack(pady=20)

load_button = tk.Button(
    frame_player,
    text="Incarca fisierul audio",
    font=("arial", 12),
    width=20,
    height=2,
    command=buton_incarca_audio
)
load_button.pack(side="left", padx=25)

play_button = tk.Button(frame_player,
                        text="Play",
                        font=("arial", 12),
                        width=10,
                        height=2,
                        bg="#2ecc71",
                        command=redă_audio_original
)
play_button.pack(side="left", padx = 25)

stop_button = tk.Button(frame_player,
                        text="Stop",
                        font=("arial", 12),
                        width=10,
                        height=2,
                        bg="#e74c3c",
                        command=opreste_audio_original
                        )
stop_button.pack(side="left", padx = 25)

info_label = tk.Label(
    root,
    text="",
    font=("Arial",12),
    fg="black",
    bg="white",
    justify="left"
)
info_label.pack(pady=20,padx=20,anchor="w")


fft_button = tk.Button(
    root,
    text="Analiza amplitudinii",
    font=("Arial",12),
    width=20,
    height=2,
    command=buton_fft
)
fft_button.pack(pady=5, padx=25, anchor="w")

specto_button = tk.Button(
    root,
    text="Analiza frecventei",
    font=("Arial",12),
    width=20,
    height=2,
    command=buton_spectograma
)
specto_button.pack(pady=10, padx=25, anchor="w")

ml_button = tk.Button(
    root,
    text="Identifică Instrument",
    font=("Arial", 12,),
    width=20,
    height=2,
    command=buton_identifica
)
ml_button.pack(pady=10, padx=25, anchor="w")

btn_autotune = tk.Button(root,
                         text="Detectează Auto-Tune",
                         font=("Arial", 12),
                         width=20,
                         height=2,
                         command=buton_click_autotune,
)
btn_autotune.pack(pady=10, padx=25, anchor="w")
root.mainloop()
