import os
import sys
import numpy as np
import sounddevice as sd
import soundfile as sf
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout,
    QHBoxLayout, QSlider, QLabel, QPushButton, QFileDialog
)
from PyQt5.QtCore import Qt


# 1. MOTOR DSP (Lógica de Audio)
class MotorDSP:
    def __init__(self):
        self.data = None
        self.fs = 44100
        self.blocksize = 1024
        self.current_frame = 0
        self.stream = None

        # Parámetros controlables por la GUI (en dB y Ratio)
        self.gate_threshold = -23.0
        self.comp_threshold = -4.0
        self.comp_ratio = 4.0
        self.master_volume = 1.0
        self.window_size = 1024
        self.env_buffer = np.zeros(self.window_size - 1)
        self.gain_buffer = np.ones(255)

    def cargar_archivo(self, filepath):
        self.detener()
        self.data, self.fs = sf.read(filepath, dtype='float32')
        if len(self.data.shape) > 1:
            self.data = np.mean(self.data, axis=1)  # Pasar a mono
        self.current_frame = 0
        self.env_buffer.fill(0.0)
        self.gain_buffer.fill(1.0)

    def moving_average(self, x, buffer):
        datos = np.concatenate((buffer, x))
        kernel = np.ones(len(buffer) + 1) / (len(buffer) + 1)
        salida = np.convolve(datos, kernel, mode='valid')
        return salida, datos[-len(buffer):]

    def audio_callback(self, outdata, frames, time, status):
        chunk = self.data[self.current_frame : self.current_frame + frames]
        self.current_frame += frames

        if len(chunk) < frames:
            chunk = np.pad(chunk, (0, frames - len(chunk)), 'constant')
            outdata[:, 0] = chunk
            raise sd.CallbackStop()

        # DSP (100% en dB)
        potencia = chunk ** 2
        envolvente, self.env_buffer = self.moving_average(potencia, self.env_buffer)
        envolvente_db = 10.0 * np.log10(np.maximum(envolvente, 1e-12))
        ganancias_db = np.zeros(len(chunk))

        # Gate y Compresor proporcional en dB
        ganancias_db[envolvente_db < self.gate_threshold] = -np.inf
        sobre_umbral = envolvente_db > self.comp_threshold
        exceso_db = envolvente_db[sobre_umbral] - self.comp_threshold
        ganancias_db[sobre_umbral] -= exceso_db * (1.0 - 1.0 / self.comp_ratio)

        # Aplicar ganancias suavizadas y volumen master
        ganancias = 10.0 ** (ganancias_db / 20.0)
        ganancias, self.gain_buffer = self.moving_average(ganancias, self.gain_buffer)
        outdata[:, 0] = chunk * ganancias * self.master_volume

    def iniciar(self):
        if self.data is None:
            return
        if self.stream is not None and not self.stream.active:
            self.detener()
        if self.stream is None:
            self.current_frame = 0
            self.env_buffer.fill(0.0)
            self.gain_buffer.fill(1.0)
            self.stream = sd.OutputStream(
                samplerate=self.fs,
                channels=1,
                callback=self.audio_callback,
                blocksize=self.blocksize,
            )
            self.stream.start()

    def detener(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None


# 2. INTERFAZ GRÁFICA (PyQt5)
class EfectosApp(QMainWindow):
    def __init__(self, motor):
        super().__init__()
        self.motor = motor
        self.initUI()

    def initUI(self):
        self.setWindowTitle('Procesador DSP en Tiempo Real - UTN FRA')
        self.setGeometry(100, 100, 420, 340)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # Selector de archivo .wav
        top_layout = QHBoxLayout()
        btn_cargar = QPushButton('Cargar Audio')
        btn_cargar.clicked.connect(self.seleccionar_archivo)
        self.lbl_archivo = QLabel("Pista: Ninguna")
        top_layout.addWidget(btn_cargar)
        top_layout.addWidget(self.lbl_archivo, stretch=1)
        main_layout.addLayout(top_layout)

        # Contenedor para los sliders
        sliders_layout = QHBoxLayout()

        # 1. Slider: Noise Gate (dB)
        self.gate_slider = self.crear_fader("Noise Gate\nUmbral", -80, 0, -23, self.actualizar_gate, sliders_layout)
        self.gate_slider.label_ref.setText("-23 dB")
        # 2. Slider: Umbral Compresor (dB)
        self.comp_thr_slider = self.crear_fader("Compresor\nUmbral", -60, 0, -4, self.actualizar_comp_thr, sliders_layout)
        self.comp_thr_slider.label_ref.setText("-4 dB")
        # 3. Slider: Ratio Compresor (R:1)
        self.comp_ratio_slider = self.crear_fader("Compresor\nRatio", 1, 20, 4, self.actualizar_comp_ratio, sliders_layout)
        self.comp_ratio_slider.label_ref.setText("4:1")
        # 4. Slider: Master Volume
        self.vol_slider = self.crear_fader("Volumen\nMaster", 0, 200, 100, self.actualizar_volumen, sliders_layout)
        self.vol_slider.label_ref.setText("100%")

        main_layout.addLayout(sliders_layout)

        # Botones de Play / Stop
        btn_layout = QHBoxLayout()
        btn_play = QPushButton('▶ Reproducir')
        btn_play.clicked.connect(self.motor.iniciar)
        btn_stop = QPushButton('■ Detener')
        btn_stop.clicked.connect(self.motor.detener)

        btn_layout.addWidget(btn_play)
        btn_layout.addWidget(btn_stop)
        main_layout.addLayout(btn_layout)

    def seleccionar_archivo(self):
        filepath, _ = QFileDialog.getOpenFileName(self, "Seleccionar Pista", "", "Audio (*.wav)")
        if filepath:
            self.lbl_archivo.setText(f"Pista: {os.path.basename(filepath)}")
            self.motor.cargar_archivo(filepath)

    def crear_fader(self, nombre, min_val, max_val, val_inicial, funcion, layout):
        vbox = QVBoxLayout()

        label = QLabel(nombre)
        label.setAlignment(Qt.AlignCenter)

        slider = QSlider(Qt.Vertical)
        slider.setMinimum(min_val)
        slider.setMaximum(max_val)
        slider.setValue(val_inicial)
        slider.valueChanged.connect(funcion)

        valor_label = QLabel(str(val_inicial))
        valor_label.setAlignment(Qt.AlignCenter)

        # Guardamos la etiqueta en el slider para actualizarla
        slider.label_ref = valor_label

        vbox.addWidget(label)
        vbox.addWidget(slider, alignment=Qt.AlignHCenter)
        vbox.addWidget(valor_label)

        layout.addLayout(vbox)
        return slider

    # Funciones de actualización en tiempo real
    def actualizar_gate(self, val):
        self.gate_slider.label_ref.setText(f"{val} dB")
        self.motor.gate_threshold = float(val)

    def actualizar_comp_thr(self, val):
        self.comp_thr_slider.label_ref.setText(f"{val} dB")
        self.motor.comp_threshold = float(val)

    def actualizar_comp_ratio(self, val):
        self.comp_ratio_slider.label_ref.setText(f"{val}:1")
        self.motor.comp_ratio = float(val)

    def actualizar_volumen(self, val):
        self.vol_slider.label_ref.setText(f"{val}%")
        self.motor.master_volume = val / 100.0


# 3. EJECUCIÓN
if __name__ == '__main__':
    app = QApplication(sys.argv)

    try:
        motor = MotorDSP()
        ventana = EfectosApp(motor)
        ventana.show()
        sys.exit(app.exec_())
    except Exception as e:
        print(f"Error al iniciar la aplicación: {e}")
