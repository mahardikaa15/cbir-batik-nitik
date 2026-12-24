import glob, os
import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import cbir

st.set_page_config(page_title='CBIR Batik Nitik', page_icon='🧵', layout='wide')
HERE = os.path.dirname(os.path.abspath(__file__))
GAL = os.path.join(HERE, 'gallery')

st.markdown("""
<style>
.block-container{padding-top:1.6rem;max-width:1250px}
.hero{background:linear-gradient(135deg,#1F3A5F 0%,#3b2a4a 55%,#8B4A2B 100%);border-radius:18px;
  padding:26px 32px;position:relative;overflow:hidden;margin-bottom:18px}
.hero:before{content:"";position:absolute;inset:0;opacity:.5;
  background-image:radial-gradient(rgba(251,246,236,.3) 1.4px,transparent 1.7px);background-size:16px 16px}
.hero h1,.hero p{position:relative;color:#FBF6EC !important;margin:0}
.hero h1{font-size:2rem;font-weight:700}
.hero p{margin-top:.35rem;opacity:.92}
.kpi{background:#fff;border:1px solid #E6D6BB;border-radius:14px;padding:14px 18px}
.kpi .l{font-size:.74rem;color:#7a6350;text-transform:uppercase;letter-spacing:.06em}
.kpi .v{font-size:1.55rem;font-weight:700;color:#1F3A5F;line-height:1.3}
.badge{display:inline-block;background:#1F3A5F;color:#FBF6EC;border-radius:999px;padding:1px 10px;
  font-size:.78rem;font-weight:700;margin-right:6px}
.small{font-size:.8rem;color:#7a6350}
div[data-testid="stTabs"] button{font-weight:600}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_meta():
    return pd.read_csv(os.path.join(GAL, 'meta.csv'))


@st.cache_resource(max_entries=1)
def load_model(path):
    sc, name, _ = cbir.parse_name(os.path.basename(path))
    return cbir.build_model(path, name), sc, name


@st.cache_data
def load_features(stem):
    return np.load(os.path.join(GAL, f'features_{stem}.npy'))


def kpi(col, label, value):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div></div>',
                 unsafe_allow_html=True)


meta = load_meta()
weights = sorted(glob.glob(os.path.join(HERE, 'models', '*.weights.h5')))
if not weights:
    st.error('Folder models/ tidak berisi file .weights.h5')
    st.stop()

st.markdown("""<div class="hero"><h1>🧵 Temu Kembali Citra Batik Nitik</h1>
<p>Cari motif batik yang mirip dengan foto Anda, lalu sempurnakan hasilnya dengan relevance feedback Rocchio.</p></div>""",
            unsafe_allow_html=True)

with st.sidebar:
    st.header('⚙️ Pengaturan')
    wpath = st.selectbox('Model', weights, format_func=lambda p: os.path.basename(p).replace('.weights.h5', ''))
    metric = st.selectbox('Ukuran jarak', cbir.METRICS)
    topk = st.select_slider('Jumlah hasil', [8, 12, 16], value=12)
    st.markdown('**Relevance feedback (Rocchio)**')
    beta = st.slider('Beta: bobot citra relevan', 0.0, 1.5, 0.75, 0.05)
    gamma = st.slider('Gamma: bobot citra tidak relevan', 0.0, 0.5, 0.15, 0.05)

model, scenario, mname = load_model(wpath)
stem = os.path.basename(wpath).replace('.weights.h5', '')
G = load_features(stem)
size = cbir.APPS[mname][1]
SC_LABEL = {0: 'Baseline ImageNet', 1: 'Fine-tuning', 2: 'Fine-tuning + augmentasi',
            3: 'Grayscale + augmentasi'}

tab_search, tab_eval, tab_gallery, tab_about = st.tabs(['🔎 Pencarian', '📊 Evaluasi', '🖼️ Galeri Motif', 'ℹ️ Tentang'])

# ---------------------------------------------------------------- Pencarian
with tab_search:
    source = st.radio('Sumber citra kueri', ['Unggah gambar', 'Contoh dari galeri'], horizontal=True)
    query_rgb, exclude, qid = None, None, None
    if source == 'Unggah gambar':
        up = st.file_uploader('Unggah foto motif batik (JPG/PNG)', type=['jpg', 'jpeg', 'png'])
        if up is not None:
            data = up.getvalue()
            bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                st.error('File tidak dapat dibaca sebagai gambar.')
            else:
                query_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                qid = ('up', up.name, len(data))
    else:
        motif = st.selectbox('Motif', sorted(meta['name'].unique()))
        row = meta[meta['name'] == motif].iloc[0]
        exclude = int(row.idx)
        query_rgb = cv2.cvtColor(cv2.imread(os.path.join(GAL, row.file)), cv2.COLOR_BGR2RGB)
        qid = ('gal', exclude)

    if query_rgb is None:
        st.info('Unggah gambar atau pilih contoh dari galeri untuk mulai.')
    else:
        state_id = (qid, stem)
        if st.session_state.get('state_id') != state_id:
            q0 = cbir.extract(model, [cbir.preprocess(query_rgb, size, scenario == 3)])[0]
            st.session_state.update(state_id=state_id, q0=q0, q=q0, round=0, prev_top=None)

        dist = cbir.distances(st.session_state.q, G, metric)
        order = np.argsort(dist, kind='stable')
        if exclude is not None:
            order = order[order != exclude]
        top = order[:topk]

        changed = '-'
        if st.session_state.prev_top is not None:
            changed = f'{len(set(top) - set(st.session_state.prev_top))} dari {topk}'
        k1, k2, k3, k4 = st.columns(4)
        kpi(k1, 'Model aktif', f'{mname}')
        kpi(k2, 'Skenario', SC_LABEL.get(scenario, scenario))
        kpi(k3, 'Putaran feedback', st.session_state.round)
        kpi(k4, 'Citra baru di hasil', changed)
        st.write('')

        left, right = st.columns([1, 3], gap='large')
        with left:
            st.markdown('**Citra kueri**')
            st.image(query_rgb, width='stretch')
        with right:
            st.markdown('**Hasil temu kembali.** Centang citra yang relevan, lalu tekan tombol di bawah.')
            cols = st.columns(4)
            checked = []
            for n, idx in enumerate(top):
                r = meta.iloc[idx]
                with cols[n % 4]:
                    with st.container(border=True):
                        st.image(os.path.join(GAL, r.file), width='stretch')
                        st.markdown(f'<span class="badge">#{n + 1}</span><b>{r["name"]}</b>'
                                    f'<br><span class="small">jarak {dist[idx]:.2f}</span>',
                                    unsafe_allow_html=True)
                        if st.checkbox('Relevan', key=f'rel_{st.session_state.round}_{idx}'):
                            checked.append(idx)

        b1, b2, _ = st.columns([2, 1, 4])
        if b1.button('Terapkan relevance feedback', type='primary', width='stretch'):
            nonrel = [i for i in top if i not in checked]
            st.session_state.prev_top = list(top)
            st.session_state.q = cbir.rocchio(st.session_state.q, G, np.array(checked, int),
                                              np.array(nonrel, int), beta, gamma)
            st.session_state.round += 1
            st.rerun()
        if b2.button('Reset', width='stretch'):
            st.session_state.q = st.session_state.q0
            st.session_state.round = 0
            st.session_state.prev_top = None
            st.rerun()

# ---------------------------------------------------------------- Evaluasi
with tab_eval:
    runs_path = os.path.join(GAL, 'runs.csv')
    if not os.path.exists(runs_path):
        st.info('File gallery/runs.csv belum ada. Salin runs.csv dari folder results di Code Ocean ke folder gallery.')
    else:
        runs = pd.read_csv(runs_path)
        c1, c2, c3 = st.columns(3)
        mode = c1.radio('Ukuran jarak', sorted(runs['mode'].unique()), horizontal=True)
        model_sel = c2.selectbox('Model', sorted(runs['model'].unique()))
        met = c3.selectbox('Metrik', [m for m in ['mAP', 'P@5', 'P@10', 'P@12', 'R@10'] if m in runs.columns])
        sub = runs[(runs['mode'] == mode) & (runs['model'] == model_sel)]
        agg = sub.groupby(['skenario', 'metode'])[met].agg(['mean', 'std']).reset_index()
        agg[['mean', 'std']] *= 100
        agg['std'] = agg['std'].fillna(0)
        agg['skenario'] = agg['skenario'].map(lambda s: f'S{s}: {SC_LABEL.get(s, s)}')
        base = alt.Chart(agg).encode(x=alt.X('skenario:N', title=None, axis=alt.Axis(labelAngle=0)),
                                     xOffset='metode:N')
        bars = base.mark_bar().encode(
            y=alt.Y('mean:Q', title=f'{met} (%)', scale=alt.Scale(zero=False)),
            color=alt.Color('metode:N', title='Metode', scale=alt.Scale(scheme='browns')),
            tooltip=['skenario', 'metode', alt.Tooltip('mean:Q', format='.2f'), alt.Tooltip('std:Q', format='.2f')])
        st.altair_chart(bars.properties(height=380), width='stretch')
        best = agg.loc[agg['mean'].idxmax()]
        st.success(f"Nilai {met} tertinggi: {best['mean']:.2f}% ({best['skenario']}, {best['metode']})")
        show = agg.assign(**{met: agg['mean'].map('{:.2f}'.format) + ' ± ' + agg['std'].map('{:.2f}'.format)})
        st.dataframe(show[['skenario', 'metode', met]], hide_index=True, width='stretch')
        st.caption(f'Rata-rata ± simpangan baku dari {sub["seed"].nunique()} seed pada data uji.')

# ---------------------------------------------------------------- Galeri
with tab_gallery:
    st.markdown(f'**{meta["cls"].nunique()} motif** dalam dataset. Satu contoh per motif.')
    q = st.text_input('Cari nama motif', '')
    firsts = meta.sort_values('idx').drop_duplicates('cls')
    if q:
        firsts = firsts[firsts['name'].str.contains(q, case=False)]
    gcols = st.columns(6)
    for n, (_, r) in enumerate(firsts.iterrows()):
        with gcols[n % 6]:
            st.image(os.path.join(GAL, r.file), caption=r['name'], width='stretch')

# ---------------------------------------------------------------- Tentang
with tab_about:
    st.markdown("""
### Tentang aplikasi
Aplikasi ini mengubah citra batik menjadi vektor fitur memakai CNN yang sudah di-fine-tune, lalu menampilkan
citra dengan jarak terdekat. Hasilnya dapat diperbaiki dengan **relevance feedback Rocchio**: citra yang Anda
tandai relevan menarik vektor kueri mendekat, sedangkan yang tidak relevan mendorongnya menjauh.

**Skenario model**
- S0: baseline ImageNet tanpa training
- S1: fine-tuning
- S2: fine-tuning dengan augmentasi
- S3: grayscale dengan augmentasi

**Dataset:** Batik Nitik 960 (Minarno, Nugroho, Soesanti), lisensi CC BY 4.0,
[doi.org/10.17632/sgh484jxzy.3](https://doi.org/10.17632/sgh484jxzy.3)

**Kode dan hasil testing:** tautan Code Ocean dapat dicantumkan di sini.

*Penulis: Melati Mahardika, Universitas Muhammadiyah Malang.*
""")
