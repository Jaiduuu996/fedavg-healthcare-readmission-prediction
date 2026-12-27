"""Download the official, CC BY 4.0 UCI dataset. No credentials needed."""
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO

URL = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"

def main():
    target=Path("data/diabetic_data.csv")
    if target.exists():
        print(f"Already present: {target}")
        return
    target.parent.mkdir(parents=True,exist_ok=True)
    with urlopen(URL,timeout=90) as response:
        with ZipFile(BytesIO(response.read())) as z:
            names=[n for n in z.namelist() if Path(n).name=="diabetic_data.csv"]
            if len(names)!=1:
                raise ValueError("Expected diabetic_data.csv in official archive.")
            target.write_bytes(z.read(names[0]))
    print(f"Saved {target}")
if __name__=="__main__":
    main()
