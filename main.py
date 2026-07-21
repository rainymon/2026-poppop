import json

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st


# ---------------------------------------------------------
# 기본 설정
# ---------------------------------------------------------
st.set_page_config(
    page_title="전국 고령화 단계구분도",
    page_icon="🗺️",
    layout="wide",
)

POPULATION_URL = (
    "https://raw.githubusercontent.com/greatsong/modudata/"
    "main/data/population_yearly.csv.gz"
)

GEOJSON_URL = (
    "https://raw.githubusercontent.com/greatsong/modudata/"
    "main/data/boundaries/sigungu_kr.geojson"
)

TARGET_YEAR = 2026


# ---------------------------------------------------------
# 코드 정리 함수
# ---------------------------------------------------------
def clean_code(series: pd.Series, length: int | None = None) -> pd.Series:
    """
    지역 코드를 문자열로 변환하고,
    CSV에서 숫자로 인식되며 생길 수 있는 '.0'을 제거합니다.
    """
    cleaned = (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )

    if length is not None:
        cleaned = cleaned.str.zfill(length)

    return cleaned


# ---------------------------------------------------------
# 데이터 불러오기
# ---------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_population_data() -> pd.DataFrame:
    """
    압축 CSV를 판다스로 직접 읽습니다.
    """
    return pd.read_csv(
        POPULATION_URL,
        compression="gzip",
        low_memory=False,
    )


@st.cache_data(show_spinner=False)
def load_geojson() -> dict:
    """
    requests로 GeoJSON을 내려받아 JSON 객체로 읽습니다.
    """
    response = requests.get(GEOJSON_URL, timeout=60)
    response.raise_for_status()

    return response.json()


# ---------------------------------------------------------
# 시군구별 고령화율 계산
# ---------------------------------------------------------
@st.cache_data(show_spinner=False)
def calculate_aging_rate(population_df: pd.DataFrame) -> pd.DataFrame:
    required_columns = {"연도", "시도", "시군구", "동", "코드"}

    missing_columns = required_columns - set(population_df.columns)

    if missing_columns:
        raise ValueError(
            "인구 데이터에 필요한 열이 없습니다: "
            + ", ".join(sorted(missing_columns))
        )

    data = population_df.copy()

    # 연도 값이 문자열 또는 숫자여도 처리할 수 있게 변환
    data["연도"] = pd.to_numeric(data["연도"], errors="coerce")

    # 2026년 자료만 사용
    data = data.loc[data["연도"] == TARGET_YEAR].copy()

    if data.empty:
        raise ValueError(f"{TARGET_YEAR}년 인구 데이터가 없습니다.")

    # 동 코드를 문자열로 변환한 후 앞 5자리 추출
    data["코드"] = clean_code(data["코드"])
    data["시군구코드"] = data["코드"].str[:5].str.zfill(5)

    # 전체 인구: '계_'로 시작하는 모든 열
    total_columns = [
        column
        for column in data.columns
        if str(column).startswith("계_")
    ]

    # 65세 이상: 계_65세 ~ 계_99세, 계_100세 이상
    elderly_columns = []

    for age in range(65, 100):
        column_name = f"계_{age}세"

        if column_name in data.columns:
            elderly_columns.append(column_name)

    if "계_100세 이상" in data.columns:
        elderly_columns.append("계_100세 이상")

    if not total_columns:
        raise ValueError("'계_'로 시작하는 인구 열을 찾지 못했습니다.")

    if not elderly_columns:
        raise ValueError("65세 이상 연령별 인구 열을 찾지 못했습니다.")

    # 쉼표가 포함된 문자열도 숫자로 변환
    population_columns = list(
        dict.fromkeys(total_columns + elderly_columns)
    )

    for column in population_columns:
        data[column] = pd.to_numeric(
            data[column]
            .astype("string")
            .str.replace(",", "", regex=False),
            errors="coerce",
        ).fillna(0)

    # 각 읍면동의 전체 인구와 65세 이상 인구 계산
    data["전체인구"] = data[total_columns].sum(axis=1)
    data["65세이상인구"] = data[elderly_columns].sum(axis=1)

    # 시군구 코드 앞 5자리 기준 집계
    sigungu = (
        data.groupby("시군구코드", as_index=False)
        .agg(
            전체인구=("전체인구", "sum"),
            고령인구=("65세이상인구", "sum"),
        )
    )

    # 고령화율 계산
    sigungu["고령화율"] = (
        sigungu["고령인구"]
        .div(sigungu["전체인구"].replace(0, pd.NA))
        .mul(100)
    )

    sigungu["고령화율"] = sigungu["고령화율"].fillna(0)

    return sigungu


# ---------------------------------------------------------
# GeoJSON 속성 테이블 만들기
# ---------------------------------------------------------
def make_boundary_table(geojson_data: dict) -> pd.DataFrame:
    rows = []

    for feature in geojson_data.get("features", []):
        properties = feature.get("properties", {})

        code = str(properties.get("코드", "")).strip()
        code = code.removesuffix(".0").zfill(5)

        # 지도에서도 정리된 코드가 사용되도록 GeoJSON 자체 속성 수정
        feature["properties"]["코드"] = code

        rows.append(
            {
                "시군구코드": code,
                "시도": properties.get("시도", ""),
                "시군구": properties.get("시군구", ""),
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------
# 단계구분도 생성
# ---------------------------------------------------------
def make_choropleth(
    map_data: pd.DataFrame,
    geojson_data: dict,
) -> go.Figure:
    custom_data = map_data[
        [
            "시도",
            "시군구",
            "전체인구",
            "고령인구",
        ]
    ].to_numpy()

    figure = go.Figure(
        go.Choropleth(
            geojson=geojson_data,
            locations=map_data["시군구코드"],
            z=map_data["고령화율"],
            featureidkey="properties.코드",
            customdata=custom_data,
            colorscale=[
                [0.00, "#fff7ec"],
                [0.20, "#fee8c8"],
                [0.40, "#fdbb84"],
                [0.60, "#fc8d59"],
                [0.80, "#e34a33"],
                [1.00, "#7f0000"],
            ],
            marker_line_color="white",
            marker_line_width=0.6,
            colorbar={
                "title": {
                    "text": "65세 이상<br>인구 비율(%)"
                },
                "thickness": 18,
                "len": 0.75,
                "ticksuffix": "%",
            },
            hovertemplate=(
                "<b>%{customdata[0]} %{customdata[1]}</b><br>"
                "고령화율: %{z:.2f}%<br>"
                "전체 인구: %{customdata[2]:,.0f}명<br>"
                "65세 이상: %{customdata[3]:,.0f}명"
                "<extra></extra>"
            ),
        )
    )

    figure.update_geos(
        fitbounds="locations",
        visible=False,
        showframe=False,
        showcoastlines=False,
        showland=False,
        showlakes=False,
        showcountries=False,
        showocean=False,
        projection_type="mercator",
        bgcolor="rgba(0,0,0,0)",
    )

    figure.update_layout(
        title={
            "text": f"{TARGET_YEAR}년 전국 시군구별 고령화율",
            "x": 0.5,
            "xanchor": "center",
        },
        height=820,
        margin={
            "l": 0,
            "r": 0,
            "t": 70,
            "b": 0,
        },
        paper_bgcolor="white",
        plot_bgcolor="white",
    )

    return figure


# ---------------------------------------------------------
# 앱 화면
# ---------------------------------------------------------
st.title("🗺️ 전국 고령화 단계구분도")

st.caption(
    "2026년 6월 주민등록 인구를 기준으로 시군구별 "
    "65세 이상 인구 비율을 나타냅니다."
)

with st.spinner("인구 데이터와 시군구 경계를 불러오는 중입니다..."):
    try:
        population = load_population_data()
        geojson = load_geojson()

        aging_data = calculate_aging_rate(population)
        boundary_data = make_boundary_table(geojson)

    except requests.RequestException as error:
        st.error(
            "GeoJSON 파일을 내려받지 못했습니다. "
            "인터넷 연결이나 GitHub 접속 상태를 확인해 주세요."
        )
        st.exception(error)
        st.stop()

    except Exception as error:
        st.error("데이터를 처리하는 중 오류가 발생했습니다.")
        st.exception(error)
        st.stop()


# 경계 파일을 기준으로 인구 통계 결합
map_data = boundary_data.merge(
    aging_data,
    on="시군구코드",
    how="left",
)

numeric_columns = ["전체인구", "고령인구", "고령화율"]

for column in numeric_columns:
    map_data[column] = pd.to_numeric(
        map_data[column],
        errors="coerce",
    )

# 인구 데이터가 결합된 지역만 지도에 표시
mapped_data = map_data.dropna(subset=["고령화율"]).copy()

if mapped_data.empty:
    st.error(
        "인구 데이터의 시군구 코드와 GeoJSON 코드가 "
        "일치하지 않습니다."
    )
    st.stop()


# ---------------------------------------------------------
# 요약 지표
# ---------------------------------------------------------
national_total = mapped_data["전체인구"].sum()
national_elderly = mapped_data["고령인구"].sum()

national_rate = (
    national_elderly / national_total * 100
    if national_total > 0
    else 0
)

highest_region = mapped_data.loc[
    mapped_data["고령화율"].idxmax()
]

lowest_region = mapped_data.loc[
    mapped_data["고령화율"].idxmin()
]

metric1, metric2, metric3 = st.columns(3)

metric1.metric(
    "전국 고령화율",
    f"{national_rate:.2f}%",
)

metric2.metric(
    "고령화율 최고 지역",
    f"{highest_region['시군구']}",
    f"{highest_region['고령화율']:.2f}%",
)

metric3.metric(
    "고령화율 최저 지역",
    f"{lowest_region['시군구']}",
    f"{lowest_region['고령화율']:.2f}%",
)


# ---------------------------------------------------------
# 지도 출력
# ---------------------------------------------------------
figure = make_choropleth(mapped_data, geojson)

st.plotly_chart(
    figure,
    use_container_width=True,
    config={
        "displayModeBar": True,
        "displaylogo": False,
        "scrollZoom": True,
        "responsive": True,
    },
)


# ---------------------------------------------------------
# 상세 표
# ---------------------------------------------------------
with st.expander("시군구별 고령화율 데이터 보기"):
    table_data = mapped_data[
        [
            "시도",
            "시군구",
            "시군구코드",
            "전체인구",
            "고령인구",
            "고령화율",
        ]
    ].copy()

    table_data = table_data.sort_values(
        "고령화율",
        ascending=False,
    )

    table_data["전체인구"] = table_data["전체인구"].round().astype("Int64")
    table_data["고령인구"] = table_data["고령인구"].round().astype("Int64")
    table_data["고령화율"] = table_data["고령화율"].round(2)

    table_data = table_data.rename(
        columns={
            "시군구코드": "코드",
            "고령인구": "65세 이상 인구",
            "고령화율": "고령화율(%)",
        }
    )

    st.dataframe(
        table_data,
        use_container_width=True,
        hide_index=True,
        column_config={
            "코드": st.column_config.TextColumn("코드"),
            "전체인구": st.column_config.NumberColumn(
                "전체 인구",
                format="%d명",
            ),
            "65세 이상 인구": st.column_config.NumberColumn(
                "65세 이상 인구",
                format="%d명",
            ),
            "고령화율(%)": st.column_config.NumberColumn(
                "고령화율",
                format="%.2f%%",
            ),
        },
    )


# ---------------------------------------------------------
# 코드 결합 상태 확인
# ---------------------------------------------------------
unmatched_boundaries = map_data.loc[
    map_data["고령화율"].isna(),
    ["시도", "시군구", "시군구코드"],
]

with st.expander("데이터 및 지역 코드 결합 정보"):
    st.write(f"- 인구 통계가 결합된 시군구: {len(mapped_data):,}개")
    st.write(f"- 경계 파일 전체 시군구: {len(boundary_data):,}개")
    st.write(
        f"- 인구 통계가 결합되지 않은 경계: "
        f"{len(unmatched_boundaries):,}개"
    )

    if not unmatched_boundaries.empty:
        st.dataframe(
            unmatched_boundaries.rename(
                columns={"시군구코드": "코드"}
            ),
            use_container_width=True,
            hide_index=True,
        )
