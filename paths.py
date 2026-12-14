import os

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.environ.get("SLW_DATA_ROOT", os.path.join(REPO_ROOT, "data"))

FULL_LABEL_JSON = os.path.join(REPO_ROOT, "data", "full_label.json")
SIMPLE_BG_LIST = os.path.join(REPO_ROOT, "data", "simple_bg_list.txt")


HAZTRUCK_IMAGES = os.path.join(DATA_ROOT, "haztruck", "data", "images_full")
INSTANCE_DIRS = os.path.join(DATA_ROOT, "haz_truck_reorg")
BEST_GEN_ROOT = os.path.join(DATA_ROOT, "gen_images", "best_gen_full")
