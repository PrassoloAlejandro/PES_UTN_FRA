import os
import sys
import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy import signal
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QSlider, QLabel, QPushButton, QGroupBox, QFileDialog,
    QProgressBar, QCheckBox
)
from PyQt5.QtCore import Qt, QTimer


# ==========================================
# 1. MOTOR DSP (Pipeline Avanzado - Etapa 2)
# ==========================================
class MotorDSP:
    def __init__(self):
        self.data = None
        self.fs = 44100
        self.blocksize = 1024
        self.current_frame = 0
        self.stream = None
        self.playing = False

        # --- Parámetros de Interfaz ---
        self.bypass = False
        self.gate_db = -50.0         # Umbral Gate en dB (-80 => OFF)
        self.comp_thresh_db = -18.0  # Umbral Compresor en dB
        self.comp_ratio = 4.0        # Ratio (:1)
        self.drive = 1.0             # Tube Drive lineal (1.0 a 5.0)
        self.gains = [1.0] * 5       # Ganancias lineales EQ (controladas en dB)
        self.reverb_mix = 0.0        # Mix de convolución (escalado 0.0 a 0.05)
        self.master_db = 0.0         # Master Output en dB

        # --- Estados para suavizado por bloque (anti-zipper / anti-clics) ---
        self.bypass_prev = 0.0
        self.drive_prev = self.drive
        self.eq_gains_prev = list(self.gains)
        self.reverb_mix_prev = self.reverb_mix
        self.master_prev = 1.0

        # --- Medidores (pico por bloque) ---
        self.vu_in = 0.0
        self.vu_out = 0.0

        self._init_filters()
        self._generar_ir_sintetica()

    def _init_filters(self):
        # 1. Detector de envolvente IIR de 1.º orden (RC digital, tau ≈ 5 ms)
        tau_env = 0.005
        alpha_env = 1.0 - np.exp(-1.0 / (tau_env * self.fs))
        self.b_env = np.array([alpha_env], dtype=np.float64)
        self.a_env = np.array([1.0, -(1.0 - alpha_env)], dtype=np.float64)
        self.zi_env = signal.lfilter_zi(self.b_env, self.a_env) * 0.0

        # 2. Suavizador de ganancia IIR de 1.º orden (tau ≈ 6 ms, equiv. a ~256 muestras)
        # Se inicializa en 1.0 (ganancia unitaria) para evitar un fade-in artificial al arrancar
        tau_gain = 0.006
        alpha_gain = 1.0 - np.exp(-1.0 / (tau_gain * self.fs))
        self.b_gain = np.array([alpha_gain], dtype=np.float64)
        self.a_gain = np.array([1.0, -(1.0 - alpha_gain)], dtype=np.float64)
        self.zi_gain = signal.lfilter_zi(self.b_gain, self.a_gain) * 1.0

        # 3. Banco de filtros EQ de 5 bandas (Butterworth orden 2)
        self.eq_b, self.eq_a, self.eq_zi = [], [], []
        cortes = [
            (100, 'lowpass'),
            ([100, 500], 'bandpass'),
            ([500, 2000], 'bandpass'),
            ([2000, 6000], 'bandpass'),
            (6000, 'highpass'),
        ]
        for corte, tipo in cortes:
            b, a = signal.butter(2, corte, btype=tipo, fs=self.fs)
            self.eq_b.append(b)
            self.eq_a.append(a)
            self.eq_zi.append(signal.lfilter_zi(b, a) * 0.0)

        # Sincronizar estados de rampa con parámetros actuales
        self.bypass_prev = 1.0 if self.bypass else 0.0
        self.drive_prev = self.drive
        self.eq_gains_prev = list(self.gains)
        self.reverb_mix_prev = self.reverb_mix
        self.master_prev = self._master_target_lin()

    def _reset_estados_audio(self):
        self._init_filters()
        if hasattr(self, 'overlap_buffer'):
            self.overlap_buffer.fill(0.0)

    def _generar_ir_sintetica(self):
        duracion_segundos = 1.5
        t = np.arange(int(self.fs * duracion_segundos)) / self.fs
        impulso_iglesia = np.random.normal(0, 1, len(t)) * np.exp(-1.5 * t)
        self.ir = ((impulso_iglesia / np.max(np.abs(impulso_iglesia))) * 0.5).astype(np.float32)
        self.overlap_buffer = np.zeros(len(self.ir) - 1, dtype=np.float32)

    def cargar_ir(self, filepath):
        was_playing = self.playing
        stream_active = bool(self.stream and self.stream.active)
        if stream_active:
            self.stream.stop()

        try:
            ir_data, ir_fs = sf.read(filepath, dtype='float32')
            if ir_data.ndim > 1:
                ir_data = np.mean(ir_data, axis=1)

            if ir_fs != self.fs:
                num_samples = max(1, int(len(ir_data) * self.fs / ir_fs))
                ir_data = signal.resample(ir_data, num_samples).astype(np.float32)

            pico = np.max(np.abs(ir_data))
            self.ir = ((ir_data / pico) * 0.5).astype(np.float32) if pico > 0 else ir_data
            self.overlap_buffer = np.zeros(len(self.ir) - 1, dtype=np.float32)
        except Exception as e:
            print(f"Error al cargar el impulso: {e}")
            self._generar_ir_sintetica()

        if stream_active and self.stream:
            self.stream.start()
        self.playing = was_playing

    def cargar_archivo(self, filepath):
        self.detener()
        data, fs = sf.read(filepath, dtype='float32')
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        self.data = data.astype(np.float32)

        if fs != self.fs:
            old_fs = self.fs
            self.fs = fs
            # Remuestrear la IR cargada para no perderla si cambia la fs de la pista
            num_samples = max(1, int(len(self.ir) * self.fs / old_fs))
            self.ir = signal.resample(self.ir, num_samples).astype(np.float32)
            self.overlap_buffer = np.zeros(len(self.ir) - 1, dtype=np.float32)

        self.current_frame = 0
        self._reset_estados_audio()

    def _master_target_lin(self):
        return 0.0 if self.master_db <= -41.0 else float(10.0 ** (self.master_db / 20.0))

    @staticmethod
    def _rampa(prev_val, target_val, n):
        if abs(prev_val - target_val) < 1e-6:
            return target_val, target_val
        return np.linspace(prev_val, target_val, n, dtype=np.float32), target_val

    def audio_callback(self, outdata, frames, time, status):
        if not self.playing or self.data is None:
            outdata.fill(0.0)
            self.vu_in, self.vu_out = 0.0, 0.0
            return

        chunk = self.data[self.current_frame : self.current_frame + frames]
        self.current_frame += frames

        if len(chunk) < frames:
            chunk = np.pad(chunk, (0, frames - len(chunk)), 'constant')
            self.playing = False
            self.current_frame = 0

        n = len(chunk)
        self.vu_in = float(np.max(np.abs(chunk)))

        # Crossfade suave para Bypass (evita clics al activar/desactivar)
        bypass_target = 1.0 if self.bypass else 0.0
        bypass_mix, self.bypass_prev = self._rampa(self.bypass_prev, bypass_target, n)
        totalmente_en_bypass = (bypass_target == 1.0) and not isinstance(bypass_mix, np.ndarray)

        if totalmente_en_bypass:
            if np.any(self.overlap_buffer):
                self.overlap_buffer.fill(0.0)
            out_chunk = chunk
        else:
            # 1. Envolvente IIR sobre potencia y paso a dBFS
            potencia = chunk ** 2
            envolvente, self.zi_env = signal.lfilter(self.b_env, self.a_env, potencia, zi=self.zi_env)
            nivel_db = 10.0 * np.log10(np.maximum(envolvente, 1e-12))

            # 2. Curva de ganancia muestra a muestra en dB (Gate -> Compresor)
            ganancia_db = np.zeros(n, dtype=np.float32)
            bajo_gate = nivel_db < self.gate_db

            sobre_comp = (~bajo_gate) & (nivel_db > self.comp_thresh_db)
            if np.any(sobre_comp):
                exceso_db = nivel_db[sobre_comp] - self.comp_thresh_db
                ratio = max(1.0, self.comp_ratio)
                ganancia_db[sobre_comp] = -exceso_db * (1.0 - 1.0 / ratio)

            # 3. Conversión dB -> lineal + suavizado IIR de ganancia (sin clics on/off)
            ganancia_lin = np.where(bajo_gate, 0.0, 10.0 ** (ganancia_db / 20.0)).astype(np.float32)
            ganancia_suave, self.zi_gain = signal.lfilter(
                self.b_gain, self.a_gain, ganancia_lin, zi=self.zi_gain
            )
            chunk_din = chunk * ganancia_suave

            # 4. Saturación (Tube Drive suavizado)
            drive_val, self.drive_prev = self._rampa(self.drive_prev, self.drive, n)
            chunk_sat = np.tanh(chunk_din * drive_val) / np.tanh(np.maximum(drive_val, 1.0))

            # 5. EQ Gráfico 5 bandas (ganancias suavizadas por bloque)
            out_eq = np.zeros(n, dtype=np.float32)
            for i in range(5):
                filtrado, self.eq_zi[i] = signal.lfilter(
                    self.eq_b[i], self.eq_a[i], chunk_sat, zi=self.eq_zi[i]
                )
                eq_gain, self.eq_gains_prev[i] = self._rampa(self.eq_gains_prev[i], self.gains[i], n)
                out_eq += filtrado * eq_gain

            # 6. Espacio acústico (Overlap-Add FFT con Mix suavizado)
            mix_val, self.reverb_mix_prev = self._rampa(self.reverb_mix_prev, self.reverb_mix, n)
            if self.reverb_mix > 0.0 or isinstance(mix_val, np.ndarray):
                conv_full = signal.fftconvolve(out_eq, self.ir, mode='full')
                ov_len = min(len(self.overlap_buffer), len(conv_full))
                conv_full[:ov_len] += self.overlap_buffer[:ov_len]

                chunk_reverb = conv_full[:n]
                self.overlap_buffer = conv_full[n:].astype(np.float32)

                wet_chunk = (out_eq * (1.0 - mix_val)) + (chunk_reverb * mix_val)
            else:
                if np.any(self.overlap_buffer):
                    self.overlap_buffer.fill(0.0)
                wet_chunk = out_eq

            # Mezcla de transición si justo se activó/desactivó Bypass en este bloque
            if isinstance(bypass_mix, np.ndarray):
                out_chunk = (chunk * bypass_mix) + (wet_chunk * (1.0 - bypass_mix))
            else:
                out_chunk = wet_chunk

        # 7. Master Output en dB suavizado
        master_gain, self.master_prev = self._rampa(self.master_prev, self._master_target_lin(), n)
        out_chunk = out_chunk * master_gain

        clipped = np.clip(out_chunk, -1.0, 1.0).astype(np.float32)
        outdata[:, 0] = clipped
        self.vu_out = float(np.max(np.abs(clipped)))

    def reproducir(self):
        if self.data is not None:
            if self.stream is None:
                self.stream = sd.OutputStream(
                    samplerate=self.fs,
                    channels=1,
                    callback=self.audio_callback,
                    blocksize=self.blocksize,
                    dtype='float32',
                )
                self.stream.start()
            elif not self.stream.active:
                self.stream.start()
            self.playing = True

    def pausar(self):
        self.playing = False

    def detener(self):
        self.playing = False
        self.current_frame = 0
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        self._reset_estados_audio()


# ==========================================
# 2. INTERFAZ GRÁFICA (PyQt5)
# ==========================================
class EfectosApp(QMainWindow):
    def __init__(self, motor):
        super().__init__()
        self.motor = motor
        self.arrastrando_progreso = False
        self.initUI()

        self.timer = QTimer()
        self.timer.timeout.connect(self.actualizar_vumetros)
        self.timer.start(33)

    def initUI(self):
        self.setWindowTitle('DSP Console: Procesamiento Embebido de Señales (UTN FRA)')
        self.setGeometry(100, 100, 1040, 560)

        self.setStyleSheet("""
            QWidget { background-color: #1e1e1e; color: #d4d4d4; font-family: 'Segoe UI'; }
            QGroupBox { border: 1px solid #3a3a3a; border-radius: 5px; margin-top: 1ex; font-weight: bold; color: #00aaff; }
            QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top center; padding: 0 3px; }
            QSlider::groove:vertical { background: #111; width: 6px; border-radius: 3px; }
            QSlider::handle:vertical { background: #00aaff; height: 14px; margin: 0 -4px; border-radius: 4px; }
            QSlider::groove:horizontal { background: #111; height: 6px; border-radius: 3px; }
            QSlider::sub-page:horizontal { background: #00aaff; border-radius: 3px; }
            QSlider::handle:horizontal { background: #00aaff; width: 14px; margin: -4px 0; border-radius: 4px; }
            QPushButton { background-color: #333; border: 1px solid #555; padding: 8px; border-radius: 4px; font-weight: bold; }
            QPushButton:hover { background-color: #444; border-color: #00aaff; }
            QProgressBar { text-align: center; border: 1px solid #333; border-radius: 2px; background: #111; }
            QProgressBar::chunk { background-color: #00aaff; }
        """)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # --- BARRA SUPERIOR ---
        top_layout = QHBoxLayout()
        self.lbl_archivo = QLabel("Pista: Ninguna")
        self.lbl_archivo.setStyleSheet("background: #111; padding: 5px; border-radius: 3px;")
        btn_cargar_pista = QPushButton("Cargar Audio")
        btn_cargar_pista.clicked.connect(self.seleccionar_archivo)

        btn_play = QPushButton('▶ Play')
        btn_play.clicked.connect(self.motor.reproducir)
        btn_pause = QPushButton('⏸ Pausa')
        btn_pause.clicked.connect(self.motor.pausar)
        btn_stop = QPushButton('■ Stop')
        btn_stop.clicked.connect(self.motor.detener)

        self.chk_bypass = QCheckBox("Bypass Efectos")
        self.chk_bypass.stateChanged.connect(
            lambda state: setattr(self.motor, 'bypass', state == Qt.Checked)
        )

        top_layout.addWidget(btn_cargar_pista)
        top_layout.addWidget(self.lbl_archivo, stretch=1)
        top_layout.addWidget(self.chk_bypass)
        top_layout.addWidget(btn_play)
        top_layout.addWidget(btn_pause)
        top_layout.addWidget(btn_stop)
        main_layout.addLayout(top_layout)

        # --- BARRA DE TIEMPO / PROGRESO ---
        progreso_layout = QHBoxLayout()
        self.lbl_tiempo_actual = QLabel("00:00")
        self.lbl_tiempo_actual.setMinimumWidth(42)
        self.lbl_tiempo_actual.setAlignment(Qt.AlignCenter)

        self.slider_progreso = QSlider(Qt.Horizontal)
        self.slider_progreso.setMinimum(0)
        self.slider_progreso.setMaximum(1000)
        self.slider_progreso.setValue(0)
        self.slider_progreso.setEnabled(False)
        self.slider_progreso.sliderPressed.connect(self._inicio_arrastre_progreso)
        self.slider_progreso.sliderReleased.connect(self._fin_arrastre_progreso)
        self.slider_progreso.valueChanged.connect(self._cambio_progreso_usuario)

        self.lbl_tiempo_total = QLabel("00:00")
        self.lbl_tiempo_total.setMinimumWidth(42)
        self.lbl_tiempo_total.setAlignment(Qt.AlignCenter)

        progreso_layout.addWidget(self.lbl_tiempo_actual)
        progreso_layout.addWidget(self.slider_progreso, stretch=1)
        progreso_layout.addWidget(self.lbl_tiempo_total)
        main_layout.addLayout(progreso_layout)

        # --- PANELES DSP ---
        dsp_layout = QHBoxLayout()

        # 1. Dinámicas (en dB + Ratio)
        grp_dinamicas = QGroupBox("Dinámicas (IIR / dB)")
        lay_dinamicas = QHBoxLayout()
        self.crear_fader(
            "Gate\n(dB)", -80, 0, -50,
            lambda v: setattr(self.motor, 'gate_db', -120.0 if v <= -80 else float(v)),
            lay_dinamicas,
            fmt=lambda v: "OFF" if v <= -80 else f"{v} dB",
        )
        self.crear_fader(
            "Comp\n(dB)", -60, 0, -18,
            lambda v: setattr(self.motor, 'comp_thresh_db', float(v)),
            lay_dinamicas,
            fmt=lambda v: f"{v} dB",
        )
        self.crear_fader(
            "Ratio\n(:1)", 10, 200, 40,
            lambda v: setattr(self.motor, 'comp_ratio', v / 10.0),
            lay_dinamicas,
            fmt=lambda v: f"{v/10:.1f}:1",
        )
        grp_dinamicas.setLayout(lay_dinamicas)
        dsp_layout.addWidget(grp_dinamicas)

        # 2. Saturación
        grp_color = QGroupBox("Saturación")
        lay_color = QHBoxLayout()
        self.crear_fader(
            "Tube\nDrive", 100, 500, 100,
            lambda v: setattr(self.motor, 'drive', v / 100.0),
            lay_color,
            fmt=lambda v: f"{v/100:.2f}x",
        )
        grp_color.setLayout(lay_color)
        dsp_layout.addWidget(grp_color)

        # 3. EQ Gráfico (en dB, con -∞ dB en el mínimo para poder mutear bandas)
        grp_eq = QGroupBox("EQ Gráfico (dB)")
        lay_eq = QHBoxLayout()
        nombres_eq = ["Sub", "Low", "Mid", "HiMid", "Air"]
        for i, nombre in enumerate(nombres_eq):
            self.crear_fader(
                nombre, -25, 6, 0,
                lambda v, idx=i: self.actualizar_eq_db(idx, v),
                lay_eq,
                fmt=lambda v: "-∞ dB" if v <= -25 else f"{v:+d} dB",
            )
        grp_eq.setLayout(lay_eq)
        dsp_layout.addWidget(grp_eq)

        # 4. Espacio Acústico
        grp_espacio = QGroupBox("Espacio Acústico")
        lay_espacio_v = QVBoxLayout()

        self.lbl_ir = QLabel("IR: Sintética")
        self.lbl_ir.setStyleSheet("color: #888; font-size: 10px;")
        self.lbl_ir.setAlignment(Qt.AlignCenter)

        btn_cargar_ir = QPushButton("Cargar IR (.wav)")
        btn_cargar_ir.clicked.connect(self.seleccionar_impulso)

        lay_espacio_fader = QHBoxLayout()
        self.crear_fader(
            "Mix", 0, 100, 0,
            lambda v: setattr(self.motor, 'reverb_mix', (v / 100.0) * 0.05),
            lay_espacio_fader,
            fmt=lambda v: f"{v}%",
        )

        lay_espacio_v.addWidget(self.lbl_ir)
        lay_espacio_v.addWidget(btn_cargar_ir)
        lay_espacio_v.addLayout(lay_espacio_fader)

        grp_espacio.setLayout(lay_espacio_v)
        dsp_layout.addWidget(grp_espacio)

        # 5. Master Output (en dB + vúmetros en escala dBFS)
        grp_master = QGroupBox("Master Output")
        lay_master = QHBoxLayout()
        self.crear_fader(
            "Master\n(dB)", -41, 12, 0,
            lambda v: setattr(self.motor, 'master_db', float(v)),
            lay_master,
            fmt=lambda v: "-∞ dB" if v <= -41 else f"{v:+d} dB",
        )

        vu_layout = QVBoxLayout()
        self.vu_in_bar = QProgressBar()
        self.vu_in_bar.setOrientation(Qt.Vertical)
        self.vu_in_bar.setMaximum(100)
        self.vu_in_bar.setTextVisible(False)
        self.vu_out_bar = QProgressBar()
        self.vu_out_bar.setOrientation(Qt.Vertical)
        self.vu_out_bar.setMaximum(100)
        self.vu_out_bar.setTextVisible(False)

        vu_labels = QHBoxLayout()
        vu_labels.addWidget(QLabel("IN"))
        vu_labels.addWidget(QLabel("OUT"))

        vu_bars = QHBoxLayout()
        vu_bars.addWidget(self.vu_in_bar)
        vu_bars.addWidget(self.vu_out_bar)

        vu_layout.addLayout(vu_bars)
        vu_layout.addLayout(vu_labels)
        lay_master.addLayout(vu_layout)

        grp_master.setLayout(lay_master)
        dsp_layout.addWidget(grp_master)

        main_layout.addLayout(dsp_layout)

    def crear_fader(self, nombre, min_val, max_val, val_inicial, funcion, layout, fmt=None):
        vbox = QVBoxLayout()
        label = QLabel(nombre)
        label.setAlignment(Qt.AlignCenter)

        slider = QSlider(Qt.Vertical)
        slider.setMinimum(min_val)
        slider.setMaximum(max_val)
        slider.setValue(val_inicial)

        formateador = fmt if fmt is not None else (lambda v: f"{v/100:.2f}")
        valor_label = QLabel(formateador(val_inicial))
        valor_label.setAlignment(Qt.AlignCenter)
        valor_label.setMinimumWidth(52)
        valor_label.setStyleSheet("color: #888;")

        slider.valueChanged.connect(
            lambda val: (valor_label.setText(formateador(val)), funcion(val))
        )

        vbox.addWidget(label)
        vbox.addWidget(slider, alignment=Qt.AlignHCenter)
        vbox.addWidget(valor_label)
        layout.addLayout(vbox)

    def actualizar_eq_db(self, indice, val_db):
        self.motor.gains[indice] = 0.0 if val_db <= -25 else float(10.0 ** (val_db / 20.0))

    def seleccionar_archivo(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar Pista", "", "Audio (*.wav *.flac *.ogg)"
        )
        if filepath:
            self.lbl_archivo.setText(f"Pista: {os.path.basename(filepath)}")
            self.motor.cargar_archivo(filepath)
            self.slider_progreso.setEnabled(True)
            self.actualizar_progreso()

    def seleccionar_impulso(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar Respuesta al Impulso", "", "Audio (*.wav *.flac *.ogg)"
        )
        if filepath:
            self.lbl_ir.setText(f"IR: {os.path.basename(filepath)}")
            self.motor.cargar_ir(filepath)

    @staticmethod
    def _formatear_tiempo(segundos):
        minutos, segs = divmod(max(0, int(segundos)), 60)
        return f"{minutos:02d}:{segs:02d}"

    def _inicio_arrastre_progreso(self):
        self.arrastrando_progreso = True

    def _fin_arrastre_progreso(self):
        self.arrastrando_progreso = False
        self._aplicar_seek(self.slider_progreso.value())

    def _cambio_progreso_usuario(self, val):
        if self.motor.data is None or len(self.motor.data) == 0:
            return
        total_seg = len(self.motor.data) / self.motor.fs
        self.lbl_tiempo_actual.setText(self._formatear_tiempo((val / 1000.0) * total_seg))
        if not self.arrastrando_progreso:
            self._aplicar_seek(val)

    def _aplicar_seek(self, val):
        if self.motor.data is None or len(self.motor.data) == 0:
            return
        nuevo_frame = int((val / 1000.0) * (len(self.motor.data) - 1))
        self.motor.current_frame = max(0, min(nuevo_frame, len(self.motor.data) - 1))

    def actualizar_progreso(self):
        if self.motor.data is None or len(self.motor.data) == 0:
            self.lbl_tiempo_actual.setText("00:00")
            self.lbl_tiempo_total.setText("00:00")
            return

        total_frames = len(self.motor.data)
        total_seg = total_frames / self.motor.fs
        self.lbl_tiempo_total.setText(self._formatear_tiempo(total_seg))

        if not self.arrastrando_progreso:
            frame_actual = min(self.motor.current_frame, total_frames)
            actual_seg = frame_actual / self.motor.fs
            self.lbl_tiempo_actual.setText(self._formatear_tiempo(actual_seg))

            pos = int((frame_actual / total_frames) * 1000)
            self.slider_progreso.blockSignals(True)
            self.slider_progreso.setValue(pos)
            self.slider_progreso.blockSignals(False)

    @staticmethod
    def _pico_a_porcentaje_dbfs(pico, piso_db=-60.0):
        db = 20.0 * np.log10(max(pico, 1e-6))
        norm = (db - piso_db) / (0.0 - piso_db)
        return int(np.clip(norm * 100.0, 0.0, 100.0))

    def actualizar_vumetros(self):
        val_in = self._pico_a_porcentaje_dbfs(self.motor.vu_in)
        val_out = self._pico_a_porcentaje_dbfs(self.motor.vu_out)

        self.vu_in_bar.setValue(val_in)
        self.vu_out_bar.setValue(val_out)

        rojo = "QProgressBar::chunk { background-color: #ff3b30; }"
        azul = "QProgressBar::chunk { background-color: #00aaff; }"
        self.vu_in_bar.setStyleSheet(rojo if val_in >= 99 else azul)
        self.vu_out_bar.setStyleSheet(rojo if val_out >= 99 else azul)

        self.actualizar_progreso()


# ==========================================
# 3. EJECUCIÓN
# ==========================================
if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    motor = MotorDSP()
    ventana = EfectosApp(motor)
    ventana.show()
    sys.exit(app.exec_())