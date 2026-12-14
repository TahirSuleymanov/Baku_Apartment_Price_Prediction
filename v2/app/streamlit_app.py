"""
Baku apartment price estimator — Streamlit app (v2).

Uses the final model of 01_model_development.ipynb (sections 10–14): an ensemble of XGBoost, LightGBM and CatBoost
that also uses the coordinates of the apartment. The user chooses the location from a list and can pin the
building on the map. Without a pin, the centre of the location is used with wider, separately calibrated
prediction intervals (section 14.2).
Estimates are for standard (cash) sale terms: mortgage eligibility and developer installment plans are set to 0.
Run locally:  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import folium
import joblib
import numpy as np
import streamlit as st
from streamlit_folium import st_folium

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR.parent))          # bina_features.py is in the repository root
from bina_features import predict_with_guardrails, haversine_km  # noqa: E402  (also needed to load the pickled pipeline)

MODEL_PATH = APP_DIR / 'bina_price_model_app.joblib'
REPO_URL = 'https://github.com/TahirSuleymanov/Baku_Apartment_Price_Prediction'
DISPLAY_NAMES = {'İçəri Şəhər m.': 'İçərişəhər m.'}   # display spelling only; the model uses the data values
DEFAULT_LOCATION = {'Bakı': 'Nəriman Nərimanov m.'}     # other cities: the location with the most listings
MIN_M2_PER_ROOM = 12      # below this, the layout is very rare in the training data (<0.01% of listings)
WELL_OFF = 20.0           # % difference beyond which a listing is "well above / below" the market (90% of test estimates are within ±20%)
MAP_HEIGHT = 380

# ---------------------------------------------------------------------------------------------
# Texts
# ---------------------------------------------------------------------------------------------
T = {
    'EN': {
        'title': 'Baku Apartment Price Estimator',
        'intro': 'Estimate the market **asking price** of an apartment in Baku, Khirdalan or Sumgait, '
                 'or check whether a listing\'s price is in line with the market. '
                 'The model was built on ~43,000 apartment sale listings (December 2026).',
        'section_location': 'Location',
        'city': 'City',
        'location': 'District / metro / settlement',
        'map_help': 'Click on the map to pin the building.',
        'pin_hint': '**Pin the building on the map for a more accurate estimate.** '
                    'Without a pin, the centre of the chosen location is used: the typical error is about {nopin:.0f}% '
                    'instead of {pin:.0f}%, and the price range is wider.',
        'pinned': 'Building pinned: {lat:.5f}, {lon:.5f}',
        'not_pinned': 'No pin: the centre of the location is used.',
        'remove_pin': 'Remove pin',
        'pin_far': 'The pin is {d:.1f} km from the centre of "{loc}", farther than most listings of this location. '
                   'Please check the location or the pin.',
        'section_apartment': 'Apartment',
        'building_type': 'Building type',
        'new': 'New building',
        'old': 'Old building',
        'area': 'Area (m²)',
        'rooms': 'Rooms',
        'floor': 'Floor',
        'floors': 'Floors in the building',
        'repair': 'Renovated',
        'deed': 'Title deed (kupça)',
        'asking': 'Listing price to check (AZN, optional)',
        'asking_help': 'Enter the price of a listing to compare it with the estimate. Leave 0 to skip.',
        'estimate': 'Estimated asking price',
        'per_m2': 'per m²',
        'interval': '{lvl:.0f}% prediction interval',
        'interval_help': 'In {cov:.0f}% of the test apartments the actual price was inside such an interval. '
                         'The interval is wider where the model is less accurate, e.g. for expensive apartments '
                         'or when the building is not pinned.',
        'interval_nopin': 'The range is wider because the building is not pinned.',
        'layout': 'Unusual layout: less than {m} m² per room is very rare. Please check the area and the number of rooms.',
        'check_title': 'Price check',
        'fair': 'In line with the market: the listing price is {d:+.1f}% from the estimate, within the expected range.',
        'above': 'Above the market: the listing price is {d:.1f}% higher than the estimate.',
        'below': 'Below the market: the listing price is {d:.1f}% lower than the estimate.',
        'well_above': 'Well above the market: the listing price is {d:.1f}% higher than the estimate. '
                      'Only about 1 in 10 estimates misses by more than 20%.',
        'well_below': 'Well below the market: the listing price is {d:.1f}% lower than the estimate. '
                      'Check the listing carefully: the price may be a down payment, or the apartment may need major repairs.',
        'check_notes': 'The estimate does not know the view or the quality of the renovation. '
                       'If the apartment is sold with a developer installment plan, the listed price is usually higher than the cash price.',
        'check_lowconf': 'This estimate has low confidence, so the price check is less reliable.',
        'check_nopin': 'Pin the building for a more reliable check.',
        'low_conf': 'Low confidence — treat this estimate with caution:',
        'out_of_scope': 'No estimate — this apartment is outside the model\'s scope:',
        'about': 'About the model',
        'about_text': (
            '- **Model:** ensemble of XGBoost, LightGBM and CatBoost, using the location and the coordinates of the building\n'
            '- **Test set ({n:,} listings, building pinned):** typical error (MdAPE) **{mdape:.1f}%**, '
            '{ppe20:.0f}% of estimates within ±20%, {ppe10:.0f}% within ±10%\n'
            '- **Without a pin** the typical error is about {nopin:.1f}%\n'
            '- **Accuracy is lower for apartments above 1M AZN** (luxury segment)\n'
            '- The model estimates **asking prices** of listings, not final transaction prices\n'
            '- Estimates are for **standard cash sale terms** (no developer installment plan)\n'
            '- Methodology, evaluation and code: [GitHub repository]({repo})'
        ),
        'share': 'The page address contains your inputs, so you can share the result by copying the link.',
        'disclaimer': 'For information only. This is not a professional valuation.',
        'reasons': {},
    },
    'AZ': {
        'title': 'Bakı mənzil qiyməti kalkulyatoru',
        'intro': 'Bakı, Xırdalan və ya Sumqayıtda mənzilin bazar **elan qiymətini** təxmin edin '
                 'və ya elandakı qiymətin bazar səviyyəsinə uyğun olub-olmadığını yoxlayın. '
                 'Model ~43 min mənzil satışı elanı əsasında qurulub (dekabr 2026).',
        'section_location': 'Yer',
        'city': 'Şəhər',
        'location': 'Rayon / metro / qəsəbə',
        'map_help': 'Binanı qeyd etmək üçün xəritədə klikləyin.',
        'pin_hint': '**Daha dəqiq təxmin üçün binanı xəritədə qeyd edin.** '
                    'Qeyd olmadan seçilmiş ərazinin mərkəzi götürülür: tipik xəta {pin:.0f}% əvəzinə təxminən {nopin:.0f}% olur, '
                    'qiymət aralığı da daha geniş olur.',
        'pinned': 'Bina qeyd olunub: {lat:.5f}, {lon:.5f}',
        'not_pinned': 'Bina qeyd olunmayıb: ərazinin mərkəzi götürülür.',
        'remove_pin': 'Qeydi sil',
        'pin_far': 'Qeyd "{loc}" ərazisinin mərkəzindən {d:.1f} km uzaqdadır, bu ərazinin elanlarının çoxundan daha uzaq. '
                   'Ərazini və ya qeydi yoxlayın.',
        'section_apartment': 'Mənzil',
        'building_type': 'Bina tipi',
        'new': 'Yeni tikili',
        'old': 'Köhnə tikili',
        'area': 'Sahə (m²)',
        'rooms': 'Otaq sayı',
        'floor': 'Mərtəbə',
        'floors': 'Binanın mərtəbə sayı',
        'repair': 'Təmirli',
        'deed': 'Kupça var',
        'asking': 'Yoxlanılacaq elan qiyməti (AZN, istəyə bağlı)',
        'asking_help': 'Elandakı qiyməti daxil edin, təxminlə müqayisə olunsun. Yoxlamaq istəmirsinizsə, 0 saxlayın.',
        'estimate': 'Təxmini elan qiyməti',
        'per_m2': 'm² üçün',
        'interval': '{lvl:.0f}% ehtimal aralığı',
        'interval_help': 'Test mənzillərinin {cov:.0f}%-ində real qiymət belə aralığın içində idi. '
                         'Modelin dəqiqliyi aşağı olan hallarda, məsələn bahalı mənzillərdə və ya bina qeyd olunmayanda, '
                         'aralıq daha genişdir.',
        'interval_nopin': 'Bina qeyd olunmadığı üçün aralıq daha genişdir.',
        'layout': 'Qeyri-adi plan: otaq başına {m} m²-dən az düşməsi çox nadirdir. Sahəni və otaq sayını yoxlayın.',
        'check_title': 'Qiymət yoxlaması',
        'fair': 'Bazar səviyyəsindədir: elan qiyməti təxmindən {d:+.1f}% fərqlənir, bu, gözlənilən aralığın daxilindədir.',
        'above': 'Bazardan bahadır: elan qiyməti təxmindən {d:.1f}% yüksəkdir.',
        'below': 'Bazardan ucuzdur: elan qiyməti təxmindən {d:.1f}% aşağıdır.',
        'well_above': 'Bazardan xeyli bahadır: elan qiyməti təxmindən {d:.1f}% yüksəkdir. '
                      'Təxminlərin təxminən 10-dan 1-i 20%-dən çox yanılır.',
        'well_below': 'Bazardan xeyli ucuzdur: elan qiyməti təxmindən {d:.1f}% aşağıdır. '
                      'Elanı diqqətlə yoxlayın: qiymət ilkin ödəniş ola bilər, ya da mənzil ciddi təmir tələb edə bilər.',
        'check_notes': 'Təxmin mənzərəni və təmirin keyfiyyətini bilmir. '
                       'Mənzil tikintidən daxili kreditlə (hissə-hissə ödənişlə) satılırsa, elan qiyməti adətən nağd qiymətdən yüksək olur.',
        'check_lowconf': 'Bu təxminin etibarlılığı aşağıdır, ona görə qiymət yoxlaması da daha az etibarlıdır.',
        'check_nopin': 'Daha etibarlı yoxlama üçün binanı xəritədə qeyd edin.',
        'low_conf': 'Aşağı etibarlılıq — bu təxmini ehtiyatla qiymətləndirin:',
        'out_of_scope': 'Təxmin yoxdur — bu mənzil modelin əhatə dairəsindən kənardadır:',
        'about': 'Model haqqında',
        'about_text': (
            '- **Model:** XGBoost, LightGBM və CatBoost ansamblı; ərazini və binanın koordinatlarını nəzərə alır\n'
            '- **Test set ({n:,} elan, bina qeyd olunmuş):** tipik xəta (MdAPE) **{mdape:.1f}%**, '
            'təxminlərin {ppe20:.0f}%-i ±20%, {ppe10:.0f}%-i ±10% daxilində\n'
            '- **Bina qeyd olunmayanda** tipik xəta təxminən {nopin:.1f}% olur\n'
            '- **1 milyon AZN-dən bahalı mənzillərdə dəqiqlik aşağıdır** (lüks seqment)\n'
            '- Model elanların **satıcı tərəfindən istənilən qiymətini** təxmin edir, real satış qiymətini yox\n'
            '- Təxmin **standart nağd satış** üçündür (tikintidən daxili kredit olmadan)\n'
            '- Metodologiya, qiymətləndirmə və kod: [GitHub repozitoriyası]({repo})'
        ),
        'share': 'Səhifənin ünvanında daxil etdiyiniz parametrlər saxlanılır: linki kopyalayıb nəticəni paylaşa bilərsiniz.',
        'disclaimer': 'Yalnız məlumat xarakteri daşıyır. Peşəkar qiymətləndirmə deyil.',
        'reasons': {
            'required field is missing': 'tələb olunan sahə boşdur',
            'city is outside the model scope': 'şəhər modelin əhatə dairəsindən kənardadır',
            'floor is above the number of floors': 'mərtəbə binanın mərtəbə sayından böyükdür',
            'location not seen in training data': 'bu ərazi train datasında olmayıb',
            'location (coordinates) outside the model area': 'qeyd olunan yer modelin əhatə etdiyi ərazidən kənardadır',
        },
    },
}


def translate_reason(reason, lang, g):
    """Reasons come from bina_features in English; translate the ones that contain numbers here."""
    if lang == 'EN':
        return reason
    dynamic = {
        f"area outside {g['min_area']}–{g['max_area']} m²": f"sahə {g['min_area']}–{g['max_area']} m² aralığından kənardadır",
        f"more than {g['max_rooms']} rooms (rare)": f"{g['max_rooms']}-dən çox otaq (nadir hal)",
        f"prediction above {g['max_pred']:,} AZN (luxury segment)": f"təxmin {g['max_pred']:,} AZN-dən yuxarıdır (lüks seqment)",
    }
    return T['AZ']['reasons'].get(reason) or dynamic.get(reason, reason)


def price_range(price, intervals):
    """Conformal prediction interval by predicted-price segment (notebook sections 13 and 14.2)."""
    i = int(np.searchsorted(intervals['bins'], price, side='right'))
    return price * np.exp(intervals['q_lo'][i]), price * np.exp(intervals['q_hi'][i])


def fmt_azn(x):
    return f"{x:,.0f} AZN"


# ---------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------
@st.cache_resource
def load_bundle(path, mtime):
    # mtime is part of the cache key, so a new model file is loaded after a redeploy without restarting the app
    return joblib.load(path)


st.set_page_config(page_title='Baku Apartment Price Estimator', page_icon='🏢', layout='centered')

bundle = load_bundle(MODEL_PATH, MODEL_PATH.stat().st_mtime)
model, g, metrics = bundle['model'], bundle['guardrails'], bundle['test_metrics']
intervals, intervals_nopin = bundle['intervals'], bundle.get('intervals_no_pin', bundle['intervals'])
locations = bundle['locations']                                   # {location: city}
centres = bundle['location_centres']                              # {location: (lat, lon)}
radius_km = bundle.get('location_radius_km', {})                  # {location: km}
nopin_mdape = bundle.get('no_pin_mdape', metrics['MdAPE'])
listing_count = model.named_steps['pre'].count_map_               # listings per location (training data)

# ---------------------------------------------------------------------------------------------
# Inputs (initial values can come from the page address, so a result can be shared as a link)
# ---------------------------------------------------------------------------------------------
LANGS, TYPES = ['EN', 'AZ'], ['yeni tikili', 'köhnə tikili']
cities = list(g['cities'])
if 'init' not in st.session_state:
    qp = st.query_params

    def q_num(key, default, cast, lo, hi):
        try:
            return min(max(cast(qp.get(key, default)), lo), hi)
        except (TypeError, ValueError):
            return default

    pin = None
    if qp.get('loc') in centres and 'lat' in qp and 'lon' in qp:
        lat, lon = q_num('lat', None, float, 39.0, 42.0), q_num('lon', None, float, 44.0, 51.0)
        if lat is not None and lon is not None:
            pin = (lat, lon)
    st.session_state.update({
        'init': True,
        'lang': qp.get('lang') if qp.get('lang') in LANGS else 'EN',
        'city': qp.get('city') if qp.get('city') in cities else cities[0],
        'loc': qp.get('loc'),
        'pin': pin, 'pin_loc': qp.get('loc') if pin else None,
        'type': qp.get('type') if qp.get('type') in TYPES else TYPES[0],
        'area': q_num('area', 80.0, float, float(g['min_area']), float(g['max_area'])),
        'rooms': q_num('rooms', 3, int, 1, 20),
        'floor': q_num('floor', 5, int, 1, 100),
        'floors': q_num('floors', 12, int, 1, 100),
        'repair': qp.get('repair', '1') == '1',
        'deed': qp.get('deed', '1') == '1',
        'price': q_num('price', 0, int, 0, 50_000_000),
    })

lang = st.radio('Language / Dil', LANGS, key='lang', horizontal=True,
                format_func=lambda x: {'EN': 'English', 'AZ': 'Azərbaycanca'}[x])
t = T[lang]

st.title(t['title'])
st.markdown(t['intro'])

# ---- location and map
st.subheader(t['section_location'])
c1, c2 = st.columns(2)
city = c1.selectbox(t['city'], cities, key='city')
city_locations = sorted(loc for loc, c in locations.items() if c == city and loc in centres)
if st.session_state.get('loc') not in city_locations:          # first load or the city was changed
    st.session_state['loc'] = DEFAULT_LOCATION.get(city) if DEFAULT_LOCATION.get(city) in city_locations \
        else max(city_locations, key=lambda loc: listing_count.get(loc, 0))
location = c2.selectbox(t['location'], city_locations, key='loc', format_func=lambda x: DISPLAY_NAMES.get(x, x))

if st.session_state['pin_loc'] != location:                      # a pin belongs to the location it was set for
    st.session_state['pin'], st.session_state['pin_loc'] = None, None
pin = st.session_state['pin']
centre = centres[location]

fmap = folium.Map(location=pin or centre, zoom_start=15 if pin else 14, control_scale=True)
folium.Circle(centre, radius=radius_km.get(location, 1.0) * 1000, color='#F2A541', weight=1,
              fill=True, fill_opacity=0.05).add_to(fmap)
if pin:
    folium.Marker(pin, icon=folium.Icon(color='orange', icon='home')).add_to(fmap)
st.caption(t['map_help'])
map_state = st_folium(fmap, height=MAP_HEIGHT, use_container_width=True, key=f'map_{location}',
                      returned_objects=['last_clicked'])
click = (map_state or {}).get('last_clicked')
if click:
    new_pin = (round(click['lat'], 6), round(click['lng'], 6))
    if new_pin != st.session_state.get('last_click'):            # a new click (st_folium repeats the last one)
        st.session_state.update({'last_click': new_pin, 'pin': new_pin, 'pin_loc': location})
        st.rerun()

if pin:
    c1, c2 = st.columns([3, 1])
    c1.caption(t['pinned'].format(lat=pin[0], lon=pin[1]))
    if c2.button(t['remove_pin']):
        st.session_state['pin'], st.session_state['pin_loc'] = None, None
        st.rerun()
    d_km = float(haversine_km(pin[0], pin[1], *centre))
    if d_km > radius_km.get(location, 1.0):
        st.warning(t['pin_far'].format(d=d_km, loc=DISPLAY_NAMES.get(location, location)))
else:
    st.caption(t['not_pinned'])
    if bundle.get('show_pin_hint', True):
        st.info(t['pin_hint'].format(pin=metrics['MdAPE'], nopin=nopin_mdape))
lat, lon = pin or centre

# ---- apartment
st.subheader(t['section_apartment'])
building_type = st.radio(t['building_type'], TYPES, key='type', horizontal=True,
                         format_func=lambda x: t['new'] if x == 'yeni tikili' else t['old'])
c1, c2 = st.columns(2)
area = c1.number_input(t['area'], min_value=float(g['min_area']), max_value=float(g['max_area']), step=1.0, format='%g', key='area')
rooms = c2.number_input(t['rooms'], min_value=1, max_value=20, step=1, key='rooms')
c1, c2 = st.columns(2)
floor = c1.number_input(t['floor'], min_value=1, max_value=100, step=1, key='floor')
floors = c2.number_input(t['floors'], min_value=1, max_value=100, step=1, key='floors')
if area / rooms < MIN_M2_PER_ROOM:
    st.info(t['layout'].format(m=MIN_M2_PER_ROOM))
c1, c2 = st.columns(2)
has_repair = c1.checkbox(t['repair'], key='repair')
has_bill_of_sale = c2.checkbox(t['deed'], key='deed')

asking = st.number_input(t['asking'], min_value=0, max_value=50_000_000, step=1000, key='price', help=t['asking_help'])

st.query_params.from_dict({
    'lang': lang, 'city': city, 'loc': location, 'type': building_type, 'area': f'{area:g}',
    'rooms': rooms, 'floor': floor, 'floors': floors, 'repair': int(has_repair), 'deed': int(has_bill_of_sale),
    **({'lat': f'{pin[0]:.6f}', 'lon': f'{pin[1]:.6f}'} if pin else {}),
    **({'price': asking} if asking else {}),
})

apartment = {
    'building_type': building_type, 'area_m2': area, 'rooms': rooms, 'floor': floor, 'floors': floors,
    'city': city, 'location': location, 'latitude': lat, 'longitude': lon,
    'has_mortgage': 0, 'has_internal_loan': 0,            # standard cash sale terms
    'has_bill_of_sale': int(has_bill_of_sale), 'has_repair': int(has_repair),
}

# ---------------------------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------------------------
main = predict_with_guardrails(model, [apartment]).iloc[0]
reasons = [translate_reason(r, lang, g) for r in main['reasons'].split('; ') if r]

st.divider()
if main['status'] == 'out_of_scope':
    st.error(t['out_of_scope'] + '\n\n' + '\n'.join(f'- {r}' for r in reasons))
else:
    price = main['pred_azn']
    iv = intervals if pin else intervals_nopin
    st.metric(t['estimate'], fmt_azn(price))
    st.caption(f"≈ {fmt_azn(price / area)} {t['per_m2']}")
    lo, hi = price_range(price, iv)
    st.markdown(f"{t['interval'].format(lvl=iv['level'] * 100)}: **{fmt_azn(round(lo, -3))} – {fmt_azn(round(hi, -3))}**",
                help=t['interval_help'].format(cov=iv['test_coverage']))
    if not pin:
        st.caption(t['interval_nopin'])
    if main['status'] == 'low_confidence':
        st.warning(t['low_conf'] + '\n\n' + '\n'.join(f'- {r}' for r in reasons))

    if asking:
        st.markdown(f"**{t['check_title']}**")
        d = (asking / price - 1) * 100
        if lo <= asking <= hi:
            st.success(t['fair'].format(d=d))
        elif d > WELL_OFF and asking > hi:
            st.error(t['well_above'].format(d=abs(d)))
        elif d < -WELL_OFF and asking < lo:
            st.error(t['well_below'].format(d=abs(d)))
        elif d > 0:
            st.warning(t['above'].format(d=abs(d)))
        else:
            st.warning(t['below'].format(d=abs(d)))
        notes = t['check_notes']
        if main['status'] == 'low_confidence':
            notes += ' ' + t['check_lowconf']
        if not pin:
            notes += ' ' + t['check_nopin']
        st.caption(notes)

with st.expander(t['about']):
    st.markdown(t['about_text'].format(n=metrics['n'], mdape=metrics['MdAPE'], ppe20=metrics['PPE20'],
                                       ppe10=metrics['PPE10'], nopin=nopin_mdape, repo=REPO_URL))
st.caption(t['share'])
st.caption(t['disclaimer'])
