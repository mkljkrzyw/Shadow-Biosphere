import os
import sys
import requests
import zipfile
import io
import pandas as pd
from typing import Optional

# Add project root to path (for running as script)
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from config import NASA_DIR, KIDA_DIR, KIDA_URL, NASA_TAP_URL
from utils.logger import get_logger

logger = get_logger("DataIngest")

def fetch_nasa_spectra(planet_name: str = "K2-18 b") -> Optional[str]:
    """
    Pobiera dane spektroskopowe z NASA Exoplanet Archive via TAP.
    
    Args:
        planet_name (str): The name of the planet to fetch.
        
    Returns:
        Optional[str]: Path to the saved file if successful, else None.
    """
    logger.info(f"Pobieranie danych TAP z NASA dla: {planet_name}...")
    
    query = f"select * from spectra where pl_name = '{planet_name}'"
    params = {
        "query": query,
        "format": "csv"
    }
    
    try:
        response = requests.get(NASA_TAP_URL, params=params, timeout=30)
        response.raise_for_status()
        
        file_path = os.path.join(NASA_DIR, f"{planet_name.replace(' ', '_')}_spectra.csv")
        with open(file_path, "wb") as f:
            f.write(response.content)
            
        logger.info(f"Zapisano dane NASA: {file_path}")
        return file_path
        
    except requests.exceptions.RequestException as e:
        logger.error(f"Błąd API NASA: {e}")
        return None

def setup_kida_dataset() -> bool:
    """
    Struktura pod plik VENOT2019.zip z bazy KIDA.
    Pobiera i rozpakowuje plik VENOT2019.zip.
    
    Returns:
        bool: True if successful, False otherwise.
    """
    logger.info("Przygotowanie struktury pod dane KIDA (VENOT2019.zip)...")
    
    target_zip = os.path.join(KIDA_DIR, "VENOT2019.zip")
    
    # Check if already extracted
    if os.path.exists(os.path.join(KIDA_DIR, "VENOT2019")):
        logger.info("Dane KIDA już istnieją. Pomijanie pobierania.")
        return True

    try:
        response = requests.get(KIDA_URL, stream=True, timeout=60)
        if response.status_code == 200:
            with open(target_zip, 'wb') as f:
                f.write(response.content)
            
            with zipfile.ZipFile(target_zip, 'r') as zip_ref:
                zip_ref.extractall(KIDA_DIR)
                
            logger.info(f"Pobrano i rozpakowano VENOT2019 do {KIDA_DIR}")
            return True
        else:
            logger.warning(f"Serwer zwrócił kod {response.status_code}. Wymagany manualny download.")
            return False
            
    except requests.exceptions.RequestException as e:
        logger.error(f"Błąd pobierania KIDA: {e}. Wymagany manualny download do: {KIDA_DIR}")
        return False
    except zipfile.BadZipFile:
        logger.error("Pobrany plik jest uszkodzony (niepoprawny ZIP).")
        if os.path.exists(target_zip):
            os.remove(target_zip)
        return False

if __name__ == "__main__":
    fetch_nasa_spectra("K2-18 b")
    setup_kida_dataset()