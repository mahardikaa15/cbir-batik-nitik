"""Fungsi bersama untuk aplikasi Streamlit CBIR Batik Nitik."""
import re
import numpy as np
import cv2
import keras
from keras import layers
from scipy.spatial.distance import cdist

APPS = {'MobileNetV2': ('mobilenet_v2', 224), 'VGG19': ('vgg19', 224), 'InceptionV3': ('inception_v3', 299)}
METRICS = ['euclidean', 'cityblock', 'cosine', 'braycurtis', 'canberra']
NAME_RE = re.compile(r'Model_Skenario(\d)_(\w+?)_seed(\d+)\.weights\.h5')


def parse_name(filename):
    m = NAME_RE.match(filename)
    return int(m.group(1)), m.group(2), int(m.group(3))


def build_model(weights_path, name):
    """Arsitektur sama dengan training; mengembalikan model fitur (GAP)."""
    module, size = APPS[name]
    base = getattr(keras.applications, name)(include_top=False, weights=None, input_shape=(size, size, 3))
    inp = keras.Input((size, size, 3))
    x = layers.Rescaling(1.0, name='cast')(inp)
    x = layers.Lambda(getattr(keras.applications, module).preprocess_input, name='prep')(x)
    x = base(x)
    feat = layers.GlobalAveragePooling2D(name='gap')(x)
    out = layers.Dropout(0.3)(feat)
    out = layers.Dense(60, activation='softmax', name='cls')(out)
    model = keras.Model(inp, out)
    model.load_weights(weights_path)
    return keras.Model(inp, feat)


def preprocess(rgb, size, gray):
    im = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    if gray:
        im = np.repeat(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2)
    return im.astype('float32')


def extract(model, images):
    return model.predict(np.stack(images), batch_size=32, verbose=0)


def distances(q, G, metric):
    return cdist(q[None], G, metric=metric)[0]


def rank(q, G, metric):
    return np.argsort(distances(q, G, metric), kind='stable')


def rocchio(q, G, rel_idx, nonrel_idx, beta, gamma):
    """Satu putaran relevance feedback Rocchio; skala vektor kueri dijaga."""
    v = q.copy()
    if len(rel_idx):
        v = v + beta * G[rel_idx].mean(0)
    if len(nonrel_idx):
        v = v - gamma * G[nonrel_idx].mean(0)
    v = np.maximum(v, 0)
    return v * (q.sum() / v.sum()) if v.sum() > 0 else q
