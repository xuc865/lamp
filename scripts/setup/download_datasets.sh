#!/usr/bin/env bash
# Download & extract datasets for PromptLT / LAMP (CoOp layout).
#
# Usage (one-click — no argument = download all B2N sets except ImageNet):
#   export DATA=/mnt/workspace/wxc/datasets
#   bash scripts/setup/download_datasets.sh
#
# Other:
#   bash scripts/setup/download_datasets.sh caltech101    # one dataset
#   bash scripts/setup/download_datasets.sh b2n           # same as no-arg default
#   SKIP_IMAGENET=0 bash scripts/setup/download_datasets.sh all
#
# Requires: wget or curl, tar/unzip. For Google Drive splits: pip install gdown
# If a step fails, see MANUAL URL printed below each function — download in browser and place files.

set -euo pipefail

DATA="${DATA:-/mnt/workspace/wxc/datasets}"
DL="${DL:-${DATA}/_downloads}"    # temporary archives
SKIP_IMAGENET="${SKIP_IMAGENET:-1}"  # set 0 to include imagenet in "all"
CONTINUE_ON_FAIL="${CONTINUE_ON_FAIL:-1}"  # 1: one dataset fails, keep going

mkdir -p "${DATA}" "${DL}"
cd "${DATA}"

log()  { printf '\033[1;32m[data]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[data]\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m[data]\033[0m %s\n' "$*" >&2; exit 1; }

have() { command -v "$1" >/dev/null 2>&1; }

download() {
  # download <url> <output_file>
  local url="$1" out="$2"
  mkdir -p "$(dirname "${out}")"
  if [[ -f "${out}" ]]; then
    warn "Already exists, skip download: ${out}"
    return 0
  fi
  log "Downloading ${out} ..."
  if have wget; then
    wget -c -O "${out}" "${url}" || return 1
  elif have curl; then
    curl -L -C - -o "${out}" "${url}" || return 1
  else
    die "Need wget or curl"
  fi
}

gdown_file() {
  # gdown_file <google_drive_file_id> <output_path>
  local fid="$1" out="$2"
  mkdir -p "$(dirname "${out}")"
  if [[ -f "${out}" ]]; then
    warn "Already exists: ${out}"
    return 0
  fi
  if ! python -c "import gdown" 2>/dev/null; then
    warn "Installing gdown ..."
    pip install -q gdown
  fi
  log "gdown ${fid} -> ${out}"
  gdown "${fid}" -O "${out}" || gdown "https://drive.google.com/uc?id=${fid}" -O "${out}"
}

extract_targz() {
  local archive="$1" dest="$2"
  mkdir -p "${dest}"
  tar -xzf "${archive}" -C "${dest}"
}

extract_tgz() {
  local archive="$1" dest="$2"
  mkdir -p "${dest}"
  tar -xzf "${archive}" -C "${dest}"
}

# ---------- datasets ----------

ds_caltech101() {
  log "=== Caltech-101 ==="
  mkdir -p caltech-101
  # Official (may be slow / blocked on some clusters):
  #   http://www.vision.caltech.edu/Image_Datasets/Caltech101/101_ObjectCategories.tar.gz
  local arc="${DL}/101_ObjectCategories.tar.gz"
  download "https://data.caltech.edu/records/mzrjq-6wc02/files/101_ObjectCategories.tar.gz?download=1" "${arc}" \
    || download "http://www.vision.caltech.edu/Image_Datasets/Caltech101/101_ObjectCategories.tar.gz" "${arc}" \
    || warn "MANUAL: download 101_ObjectCategories.tar.gz -> extract under ${DATA}/caltech-101/"
  if [[ -f "${arc}" ]]; then
    tar -xzf "${arc}" -C caltech-101
  fi
  gdown_file "1hyarUivQE36mY6jSomru6Fjd-JzwcCzN" "caltech-101/split_zhou_Caltech101.json" \
    || warn "MANUAL split: https://drive.google.com/file/d/1hyarUivQE36mY6jSomru6Fjd-JzwcCzN/view"
  log "Expect: caltech-101/101_ObjectCategories/  caltech-101/split_zhou_Caltech101.json"
}

ds_food101() {
  log "=== Food-101 ==="
  local arc="${DL}/food-101.tar.gz"
  download "https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/food-101.tar.gz" "${arc}" \
    || warn "MANUAL: https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/"
  if [[ -f "${arc}" ]]; then
    tar -xzf "${arc}" -C "${DATA}"
  fi
  gdown_file "1QK0tGi096I0Ba6kggatX1ee6dJFIcEJl" "food-101/split_zhou_Food101.json" \
    || warn "MANUAL split: https://drive.google.com/file/d/1QK0tGi096I0Ba6kggatX1ee6dJFIcEJl/view"
  log "Expect: food-101/images/  food-101/split_zhou_Food101.json"
}

ds_oxford_flowers() {
  log "=== Oxford Flowers-102 ==="
  mkdir -p oxford_flowers
  local img="${DL}/102flowers.tgz" lab="${DL}/imagelabels.mat"
  download "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz" "${img}" \
    || warn "MANUAL images: https://www.robots.ox.ac.uk/~vgg/data/flowers/102/"
  download "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/imagelabels.mat" "${lab}" \
    || warn "MANUAL labels: imagelabels.mat from VGG Flowers102"
  [[ -f "${img}" ]] && tar -xzf "${img}" -C oxford_flowers
  [[ -f "${lab}" ]] && cp "${lab}" oxford_flowers/
  gdown_file "1AkcxCXeK_RCGCEC_GvmWxjcjaNhu-at0" "oxford_flowers/cat_to_name.json"
  gdown_file "1Pp0sRXzZFZq15zVOzKjKBu4A9i01nozT" "oxford_flowers/split_zhou_OxfordFlowers.json"
  # VGG tarball extracts jpg/ at repo root — move if needed
  [[ -d jpg && ! -d oxford_flowers/jpg ]] && mv jpg oxford_flowers/
  log "Expect: oxford_flowers/jpg/  imagelabels.mat  cat_to_name.json  split_zhou_OxfordFlowers.json"
}

ds_stanford_cars() {
  log "=== Stanford Cars ==="
  mkdir -p stanford_cars
  local tr="${DL}/cars_train.tgz" te="${DL}/cars_test.tgz" dk="${DL}/car_devkit.tgz"
  download "http://ai.stanford.edu/~jkrause/car196/cars_train.tgz" "${tr}" \
    || warn "MANUAL train: http://ai.stanford.edu/~jkrause/car196/cars_train.tgz"
  download "http://ai.stanford.edu/~jkrause/car196/cars_test.tgz" "${te}" \
    || warn "MANUAL test: http://ai.stanford.edu/~jkrause/car196/cars_test.tgz"
  download "https://ai.stanford.edu/~jkrause/cars/car_devkit.tgz" "${dk}" \
    || warn "MANUAL devkit: https://ai.stanford.edu/~jkrause/cars/car_devkit.tgz"
  [[ -f "${tr}" ]] && tar -xzf "${tr}" -C stanford_cars
  [[ -f "${te}" ]] && tar -xzf "${te}" -C stanford_cars
  [[ -f "${dk}" ]] && tar -xzf "${dk}" -C stanford_cars
  download "http://ai.stanford.edu/~jkrause/car196/cars_test_annos_withlabels.mat" "stanford_cars/cars_test_annos_withlabels.mat" \
    || warn "MANUAL: cars_test_annos_withlabels.mat"
  gdown_file "1ObCFbaAgVu0I-k_Au-gIUcefirdAuizT" "stanford_cars/split_zhou_StanfordCars.json"
  log "Expect: stanford_cars/cars_train/ cars_test/ devkit/ split_zhou_StanfordCars.json"
}

ds_fgvc_aircraft() {
  log "=== FGVC Aircraft ==="
  local arc="${DL}/fgvc-aircraft-2013b.tar.gz"
  download "https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/archives/fgvc-aircraft-2013b.tar.gz" "${arc}" \
    || warn "MANUAL: https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/archives/"
  if [[ -f "${arc}" ]]; then
    tar -xzf "${arc}" -C "${DL}"
  fi
  if [[ -d "${DL}/fgvc-aircraft-2013b/data" ]]; then
    rm -rf fgvc_aircraft
    mv "${DL}/fgvc-aircraft-2013b/data" fgvc_aircraft
  fi
  log "Expect: fgvc_aircraft/images/  variants.txt  images_variant_*.txt"
}

ds_sun397() {
  log "=== SUN397 ==="
  mkdir -p sun397
  local img="${DL}/SUN397.tar.gz" part="${DL}/Partitions.zip"
  download "http://vision.princeton.edu/projects/2010/SUN/SUN397.tar.gz" "${img}" \
    || warn "MANUAL: http://vision.princeton.edu/projects/2010/SUN/SUN397.tar.gz"
  download "https://vision.princeton.edu/projects/2010/SUN/download/Partitions.zip" "${part}" \
    || warn "MANUAL: Partitions.zip from Princeton SUN397 page"
  [[ -f "${img}" ]] && tar -xzf "${img}" -C sun397
  if [[ -f "${part}" ]]; then
    unzip -q -o "${part}" -d sun397
  fi
  gdown_file "1y2RD81BYuiyvebdN-JymPfyWYcd8_MUq" "sun397/split_zhou_SUN397.json"
  log "Expect: sun397/SUN397/  split_zhou_SUN397.json"
}

ds_dtd() {
  log "=== DTD ==="
  local arc="${DL}/dtd-r1.0.1.tar.gz"
  download "https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz" "${arc}" \
    || warn "MANUAL: https://www.robots.ox.ac.uk/~vgg/data/dtd/download/"
  if [[ -f "${arc}" ]]; then
    tar -xzf "${arc}" -C "${DATA}"
  fi
  gdown_file "1u3_QfB467jqHgNXC00UIzbLZRQCg2S7x" "dtd/split_zhou_DescribableTextures.json"
  log "Expect: dtd/images/  split_zhou_DescribableTextures.json"
}

ds_eurosat() {
  log "=== EuroSAT ==="
  mkdir -p eurosat
  local arc="${DL}/EuroSAT.zip"
  download "http://madm.dfki.de/files/sentinel/EuroSAT.zip" "${arc}" \
    || warn "MANUAL: http://madm.dfki.de/files/sentinel/EuroSAT.zip"
  if [[ -f "${arc}" ]]; then
    unzip -q -o "${arc}" -d eurosat
    # zip may create EuroSAT/2750 or 2750 at top level
    if [[ -d eurosat/EuroSAT ]]; then
      shopt -s dotglob
      mv eurosat/EuroSAT/* eurosat/ 2>/dev/null || true
      rmdir eurosat/EuroSAT 2>/dev/null || true
      shopt -u dotglob
    fi
  fi
  gdown_file "1Ip7yaCWFi0eaOFUGga0lUdVi_DDQth1o" "eurosat/split_zhou_EuroSAT.json"
  log "Expect: eurosat/2750/  split_zhou_EuroSAT.json"
}

ds_ucf101() {
  log "=== UCF101 (midframes) ==="
  mkdir -p ucf101
  local arc="${DL}/UCF-101-midframes.zip"
  gdown_file "10Jqome3vtUA2keJkNanAiFpgbyC9Hc2O" "${arc}" \
    || warn "MANUAL midframes: https://drive.google.com/file/d/10Jqome3vtUA2keJkNanAiFpgbyC9Hc2O/view"
  if [[ -f "${arc}" ]]; then
    unzip -q -o "${arc}" -d ucf101
  fi
  gdown_file "1I0S0q91hJfsV9Gf4xDIjgDq4AqBNJb1y" "ucf101/split_zhou_UCF101.json"
  log "Expect: ucf101/UCF-101-midframes/  split_zhou_UCF101.json"
}

ds_oxford_pets() {
  log "=== Oxford Pets (optional, for CD) ==="
  mkdir -p oxford_pets
  download "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz" "${DL}/pets_images.tar.gz" \
    || warn "MANUAL: https://www.robots.ox.ac.uk/~vgg/data/pets/"
  download "https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz" "${DL}/pets_annotations.tar.gz" \
    || true
  [[ -f "${DL}/pets_images.tar.gz" ]] && tar -xzf "${DL}/pets_images.tar.gz" -C oxford_pets
  [[ -f "${DL}/pets_annotations.tar.gz" ]] && tar -xzf "${DL}/pets_annotations.tar.gz" -C oxford_pets
  gdown_file "1501r8Ber4nNKvmlFVQZ8SeUHTcdTTEqs" "oxford_pets/split_zhou_OxfordPets.json"
}

ds_imagenet() {
  log "=== ImageNet ILSVRC2012 (LARGE ~150GB) ==="
  warn "ImageNet must be downloaded manually from https://image-net.org/"
  warn "Then organize as: ${DATA}/imagenet/images/train/  imagenet/images/val/"
  mkdir -p imagenet
  gdown_file "1-61f_ol79pViBFDG_IDlUQSwoLcn2XXF" "imagenet/classnames.txt" \
    || warn "MANUAL classnames: https://drive.google.com/file/d/1-61f_ol79pViBFDG_IDlUQSwoLcn2XXF/view"
  log "Expect: imagenet/images/train/  imagenet/images/val/  imagenet/classnames.txt"
}

ds_imagenetv2() {
  log "=== ImageNet-V2 ==="
  mkdir -p imagenetv2
  local arc="${DL}/imagenetv2-matched-frequency.tar.gz"
  download "https://s3-us-west-2.amazonaws.com/imagenetv2public/imagenetv2-matched-frequency.tar.gz" "${arc}" \
    || warn "MANUAL: https://github.com/modestyachts/ImageNetV2"
  if [[ -f "${arc}" ]]; then
    tar -xzf "${arc}" -C imagenetv2
  fi
  [[ -f imagenet/classnames.txt ]] && cp imagenet/classnames.txt imagenetv2/ \
    || warn "Need imagenet/classnames.txt first (run ds_imagenet or copy manually)"
}

ds_imagenet_sketch() {
  log "=== ImageNet-Sketch ==="
  warn "MANUAL: clone https://github.com/HaohanWang/ImageNet-Sketch and extract images/ to ${DATA}/imagenet-sketch/"
  mkdir -p imagenet-sketch
  [[ -f imagenet/classnames.txt ]] && cp imagenet/classnames.txt imagenet-sketch/ || true
}

ds_imagenet_a() {
  log "=== ImageNet-A ==="
  mkdir -p imagenet-adversarial
  warn "MANUAL: https://github.com/hendrycks/natural-adv-examples -> imagenet-adversarial/imagenet-a/"
  [[ -f imagenet/classnames.txt ]] && cp imagenet/classnames.txt imagenet-adversarial/ || true
}

ds_imagenet_r() {
  log "=== ImageNet-R ==="
  mkdir -p imagenet-rendition
  warn "MANUAL: https://github.com/hendrycks/imagenet-r -> imagenet-rendition/imagenet-r/"
  [[ -f imagenet/classnames.txt ]] && cp imagenet/classnames.txt imagenet-rendition/ || true
}

verify_one() {
  local name="$1" path="$2"
  if [[ -e "${path}" ]]; then
    log "OK  ${name}"
  else
    warn "MISSING ${name}  (expected: ${path})"
  fi
}

verify_all() {
  log "=== Verification under ${DATA} ==="
  verify_one caltech101     "caltech-101/101_ObjectCategories"
  verify_one food101        "food-101/images"
  verify_one oxford_flowers "oxford_flowers/jpg"
  verify_one stanford_cars  "stanford_cars/cars_train"
  verify_one fgvc_aircraft  "fgvc_aircraft/images"
  verify_one sun397         "sun397/SUN397"
  verify_one dtd            "dtd/images"
  verify_one eurosat        "eurosat/2750"
  verify_one ucf101         "ucf101/UCF-101-midframes"
  verify_one imagenet       "imagenet/images/val"
}

run_one() {
  local name="$1" ec=0
  set +e
  case "$name" in
    caltech101|caltech) ds_caltech101 ;;
    food101|food) ds_food101 ;;
    oxford_flowers|flowers) ds_oxford_flowers ;;
    stanford_cars|cars) ds_stanford_cars ;;
    fgvc_aircraft|aircraft) ds_fgvc_aircraft ;;
    sun397|sun) ds_sun397 ;;
    dtd) ds_dtd ;;
    eurosat) ds_eurosat ;;
    ucf101|ucf) ds_ucf101 ;;
    oxford_pets|pets) ds_oxford_pets ;;
    imagenet) ds_imagenet ;;
    imagenetv2|in_v2) ds_imagenetv2 ;;
    imagenet_sketch|in_sketch) ds_imagenet_sketch ;;
    imagenet_a|in_a) ds_imagenet_a ;;
    imagenet_r|in_r) ds_imagenet_r ;;
    verify) verify_all ;;
    b2n)
      ds_caltech101
      ds_oxford_flowers
      ds_stanford_cars
      ds_food101
      ds_fgvc_aircraft
      ds_sun397
      ds_dtd
      ds_eurosat
      ds_ucf101
      if [[ "${SKIP_IMAGENET}" == "0" ]]; then ds_imagenet; fi
      verify_all
      ;;
    all)
      ds_caltech101
      ds_food101
      ds_oxford_flowers
      ds_stanford_cars
      ds_fgvc_aircraft
      ds_sun397
      ds_dtd
      ds_eurosat
      ds_ucf101
      ds_oxford_pets
      if [[ "${SKIP_IMAGENET}" == "0" ]]; then
        ds_imagenet
        ds_imagenetv2
        ds_imagenet_sketch
        ds_imagenet_a
        ds_imagenet_r
      else
        warn "Skipping ImageNet family (SKIP_IMAGENET=1). Set SKIP_IMAGENET=0 to include."
      fi
      verify_all
      ;;
    *)
      set -e
      die "Unknown dataset: ${name}. Try: caltech101 food101 ... b2n all verify"
      ;;
  esac
  ec=$?
  set -e
  return "${ec}"
}

usage() {
  cat <<EOF
Usage: DATA=/mnt/workspace/wxc/datasets bash $0 [name ...]

One-click (default): no arguments -> download all B2N datasets (9 sets, no ImageNet)

Names: caltech101 food101 oxford_flowers stanford_cars fgvc_aircraft \\
       sun397 dtd eurosat ucf101 oxford_pets \\
       imagenet imagenetv2 imagenet_sketch imagenet_a imagenet_r \\
       b2n  all  verify  help

Examples:
  bash $0                  # one-click B2N
  bash $0 caltech101       # single dataset
  SKIP_IMAGENET=0 bash $0 all
  CONTINUE_ON_FAIL=0 bash $0 b2n   # stop on first error
EOF
}

main() {
  log "DATA=${DATA}"
  log "Temp archives: ${DL}"
  if [[ $# -lt 1 ]]; then
    log "No argument: running one-click target 'b2n' (9 datasets, SKIP_IMAGENET=${SKIP_IMAGENET})"
    set -- b2n
  fi
  if [[ "$1" == "help" || "$1" == "-h" || "$1" == "--help" ]]; then
    usage
    exit 0
  fi
  local failed=0
  for n in "$@"; do
    if run_one "$n"; then
      log "Finished: ${n}"
    else
      warn "Failed: ${n} (see MANUAL hints above; re-run: bash $0 ${n})"
      failed=1
      if [[ "${CONTINUE_ON_FAIL}" != "1" ]]; then
        exit 1
      fi
    fi
  done
  if [[ "$failed" == "1" ]]; then
    warn "Some datasets failed. Re-run failed names only, then: bash $0 verify"
    exit 1
  fi
}

main "$@"
