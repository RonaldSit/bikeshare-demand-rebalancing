#!/usr/bin/env bash
# Downloads the 2024 public data for both cities into ${RAW_DIR:-data/raw}.
#
#   nyc/      Citi Bike monthly trip files (≈5.5 GB of zips), Citi Bike Data License Agreement
#             https://s3.amazonaws.com/tripdata/  (licence: https://ride.citibikenyc.com/data-sharing-policy)
#   toronto/  Bike Share Toronto ridership 2024 (≈206 MB zip), Open Government Licence – Toronto
#             https://open.toronto.ca/dataset/bike-share-toronto-ridership-data/
#   weather/  NOAA ISD-Lite hourly + GHCN-Daily (public domain), NOAA open data on AWS
#
# Raw files are never committed (size); everything downstream is rebuilt from them.
set -euo pipefail
RAW_DIR="${RAW_DIR:-data/raw}"
mkdir -p "$RAW_DIR"/{nyc,toronto,weather}

fetch() {  # url dest
  if [ -s "$2" ]; then echo "have $2"; return; fi
  echo "get  $1"
  curl -fsSL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"
}

for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
  fetch "https://s3.amazonaws.com/tripdata/2024${m}-citibike-tripdata.zip" "$RAW_DIR/nyc/2024${m}-citibike-tripdata.zip"
done

TORONTO_URL="https://opendata.toronto.ca/toronto.parking.authority/bike-share-toronto-ridership-data/bikeshare-ridership-2024.zip"
fetch "$TORONTO_URL" "$RAW_DIR/toronto/bikeshare-ridership-2024.zip" || {
  echo "Could not download Toronto data. Download it from the URL above into $RAW_DIR/toronto/." >&2; }

for s in 725053-94728 712650-99999; do
  fetch "https://s3.amazonaws.com/noaa-isd-pds/isd-lite/data/2024/${s}-2024.gz" "$RAW_DIR/weather/${s}-2024.gz"
done
for g in USW00094728 CA006158355; do
  fetch "https://s3.amazonaws.com/noaa-ghcn-pds/csv/by_station/${g}.csv" "$RAW_DIR/weather/ghcn-${g}.csv"
done
echo "done: $RAW_DIR"
