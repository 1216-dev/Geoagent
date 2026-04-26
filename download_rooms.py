import os
import urllib.request
os.makedirs("data/raw/images", exist_ok=True)
urls = [
    ("https://images.unsplash.com/photo-1555041469-a586c61ea9bc", "data/raw/images/room1.jpg"),
    ("https://images.unsplash.com/photo-1540518614846-7eded433c457", "data/raw/images/room2.jpg")
]

for url, path in urls:
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with open(path, "wb") as f:
            f.write(urllib.request.urlopen(req).read())
        print(f"Saved {path}")
    except Exception as e:
        print(f"Failed {url}: {e}")
