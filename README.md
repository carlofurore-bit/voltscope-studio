# VoltScope Studio

Accelerometer acquisition and signal analysis for the National Instruments NI 9234.

![VoltScope](assets/voltscope_logo_128.png)

Configure sensor channels, record signals and inspect time histories. Explore the [acquisition interface](src/app/acquisition_tab.py), [analysis interface](src/app/analysis_tab.py) and [signal processing code](src/signal_utils.py).

Install NI-DAQmx for hardware capture. Install Python dependencies with `python -m pip install -r requirements.txt`, then run `python src/ni9234_app.py`.
