import os
import requests
import zipfile
import io
import pandas as pd

# Konfiguracja ścieżek
DATA_DIR = "data"
NASA_DIR = os.path.join(DATA_DIR, "nasa")
KIDA_DIR = os.path.join(DATA_DIR, "kida")

os.makedirs(NASA_DIR, exist_ok=True)
os.makedirs(KIDA_DIR, exist_ok=True)

def fetch_nasa_spectra(planet_name="K2-18 b"):
    """Pobiera dane spektroskopowe z NASA Exoplanet Archive via TAP."""
    print(f"Pobieranie danych TAP z NASA dla: {planet_name}...")
    base_url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
    
    # Zapytanie SQL do protokołu TAP
    query = f"select * from spectra where pl_name = '{planet_name}'"
    params = {
        "query": query,
        "format": "csv"
    }
    
    response = requests.get(base_url, params=params)
    
    if response.status_code == 200:
        file_path = os.path.join(NASA_DIR, f"{planet_name.replace(' ', '_')}_spectra.csv")
        with open(file_path, "wb") as f:
            f.write(response.content)
        print(f"Zapisano dane NASA: {file_path}")
    else:
        print(f"Błąd API NASA: {response.status_code}")

def setup_kida_dataset():
    """
    Struktura pod plik VENOT2019.zip z bazy KIDA.
    Wymaga bezpośredniego linku lub manualnego wrzucenia pliku do folderu data/kida/, 
    jeśli API KIDA blokuje zapytania bez autoryzacji.
    """
    print("Przygotowanie struktury pod dane KIDA (VENOT2019.zip)...")
    kida_url = "https://kida.astrochem-tools.org/download/VENOT2019.zip" # Przykładowy endpoint
    
    try:
        response = requests.get(kida_url, stream=True)
        if response.status_code == 200:
            with zipfile.ZipFile(io.BytesIO(response.content)) as zip_ref:
                zip_ref.extractall(KIDA_DIR)
            print(f"Rozpakowano VENOT2019 do {KIDA_DIR}")
        else:
            print("Pobieranie automatyczne KIDA zablokowane. Umieść plik VENOT2019.zip ręcznie w data/kida/")
    except Exception as e:
        print(f"Błąd pobierania KIDA: {e}. Wymagany manualny download do: {KIDA_DIR}")

if __name__ == "__main__":
    fetch_nasa_spectra("K2-18 b")
    setup_kida_dataset()