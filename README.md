# 군 병사 질병 예측 AI 코드 흐름 상세 분석

## 1. 시스템 초기화 단계

### 클래스 생성자(**init**)

- **self.model**: 학습된 머신러닝 모델을 저장할 변수, 초기값은 None
- **self.feature_columns**: 모델 입력에 사용할 17개 피처 컬럼명을 저장할 리스트, 초기값은 None
- **self.target_diseases**: 예측 대상인 8개 질병명을 저장하는 리스트
  - heat_stroke, respiratory_infection, cardiovascular_stress, dehydration
  - asthma_attack, skin_infection, pneumonia_risk, diabetes_complication

---

## 2. 데이터 전처리 단계

### prepare_data() 함수 흐름

**입력**: soldier_data (딕셔너리 리스트 - 각 병사의 원시 데이터)
**출력**: processed_df (전처리 완료된 pandas DataFrame)

#### 2-1. DataFrame 변환

- 딕셔너리 리스트를 pandas DataFrame으로 변환하여 행렬 구조의 데이터로 만듦

#### 2-2. 피처 컬럼 정의

**self.feature_columns**에 17개 피처를 정의:

- **환경 변수(3개)**: env_temperature, env_humidity, env_air_quality
- **생체 정보(3개)**: body_temperature, heart_rate, oxygen_saturation
- **기존 질병(7개)**: existing_asthma, existing_diabetes, existing_hypertension, existing_heart_disease, existing_respiratory, existing_skin_condition, existing_allergy
- **추가 요소(4개)**: age, bmi, stress_level, sleep_hours, exercise_intensity

#### 2-3. 결측치 처리(\_handle_missing_values)

- **numeric_cols**: 수치형 변수 리스트 (체온, 심박수, 산소포화도, 나이, BMI)
- **binary_cols**: 바이너리 변수 리스트 (existing\_로 시작하는 모든 질병 컬럼)
- 수치형은 중앙값으로, 바이너리는 0으로 결측치 채움

#### 2-4. 이상치 처리(\_handle_outliers)

- **outlier_ranges**: 각 생체정보의 허용 범위를 정의한 딕셔너리
  - 체온: 35.0~42.0℃, 심박수: 40~200bpm, 산소포화도: 70~100%
- clip 함수로 범위를 벗어나는 값을 경계값으로 조정

#### 2-5. 피처 스케일링(\_feature_scaling)

- 현재는 원본 데이터를 그대로 반환 (랜덤포레스트는 스케일에 민감하지 않음)

---

## 3. 위험도 규칙 생성 단계

### create_risk_rules() 함수 흐름

**입력**: df (전처리된 DataFrame)
**출력**: risk_labels (numpy array, shape: 병사 수 × 8개 질병)

#### 3-1. 반복문 구조

- **risk_labels**: 모든 병사의 위험도를 저장할 빈 리스트
- **diseases_risk**: 각 병사별 8개 질병의 위험도를 저장하는 리스트 (0으로 초기화)

#### 3-2. 각 질병별 위험도 계산 로직

**열사병**: (고온 + 고습) 또는 고체온 조건 확인
**호흡기감염**: 기존 호흡기 질환 + (고습 또는 저산소포화도)
**심혈관스트레스**: 기존 심혈관 질환 + (빈맥 또는 서맥)
**탈수**: (고온 + 저습) + 빈맥
**천식발작**: 기존 천식 + (나쁜 공기질 또는 저산소포화도)
**피부감염**: 기존 피부질환 + (고습 + 고온)
**폐렴위험**: 기존 호흡기 질환 + (고체온 + 저산소포화도)
**당뇨합병증**: 기존 당뇨 + (고스트레스 또는 수면부족)

#### 3-3. 추가 위험 조건

- **극심한 저산소증** (90% 미만): 호흡기감염, 폐렴위험 자동 위험 설정
- **고열** (38.5℃ 초과): 열사병, 호흡기감염 자동 위험 설정

---

## 4. 모델 학습 단계

### train_model() 함수 흐름

**입력**: soldier_data (학습용 병사 데이터)

#### 4-1. 데이터 준비

- **processed_df**: prepare_data()로 전처리된 DataFrame
- **X**: feature_columns에 해당하는 피처만 선택한 입력 데이터
- **y**: create_risk_rules()로 생성한 위험도 레이블

#### 4-2. 모델 정의

- **base_classifier**: RandomForestClassifier 객체
  - n_estimators=100: 100개의 결정트리
  - max_depth=10: 최대 깊이 10 (과적합 방지)
  - random_state=42: 재현성을 위한 시드 고정
- **self.model**: MultiOutputClassifier로 감싼 다중 출력 분류기

#### 4-3. 학습 실행

- fit() 메서드로 X와 y를 사용하여 모델 학습
- 각 질병별로 독립적인 분류기가 동시에 학습됨

---

## 5. 예측 수행 단계

### predict_diseases() 함수 흐름

**입력**: new_soldier_data (새 병사의 딕셔너리 데이터)
**출력**: result (예측 결과를 담은 딕셔너리)

#### 5-1. 사전 검사

- **self.model**이 None인지 확인 (학습 여부 검사)

#### 5-2. 입력 데이터 처리

- **input_df**: prepare_data()로 전처리된 DataFrame
- **X_new**: feature_columns에 해당하는 피처 데이터

#### 5-3. 예측 실행

- **predictions**: predict()로 얻은 0/1 이진 예측값 (8개 질병)
- **prediction_probs**: predict_proba()로 얻은 각 질병별 확률값

#### 5-4. 결과 구조화

- **result**: 결과를 담을 딕셔너리
  - soldier_id: 병사 이름
  - vital_signs: 3가지 생체정보 (체온, 심박수, 산소포화도)
  - predicted_risks: 상세 위험도 정보 리스트
  - high_risk_diseases: 고위험 질병명 리스트
  - recommendations: 권장사항 리스트

#### 5-5. 위험 질병 처리

- predictions에서 1로 예측된 질병들만 처리
- 각 질병의 확률값을 계산하여 predicted_risks에 추가
- 질병명을 high_risk_diseases에 추가

---

## 6. 권장사항 생성 단계

### \_generate_recommendations() 함수 흐름

**입력**: high_risk_diseases (고위험 질병 리스트), vital_signs (생체정보 딕셔너리)
**출력**: recommendations (권장사항 리스트)

#### 6-1. 생체정보 기반 권장사항

- **체온 검사**: 38℃ 초과 시 고열 경고, 36℃ 미만 시 저체온 경고
- **심박수 검사**: 100bpm 초과 시 빈맥 경고, 60bpm 미만 시 서맥 경고
- **산소포화도 검사**: 90% 미만 시 심각한 경고, 95% 미만 시 주의 경고

#### 6-2. 질병별 권장사항

- **disease_recommendations**: 각 질병에 대한 구체적 대응 방안을 담은 딕셔너리
- high_risk_diseases 리스트의 각 질병에 대해 해당 권장사항을 추가

#### 6-3. 기본 메시지

- 권장사항이 없으면 "정상" 메시지 제공

---

## 7. 전체 실행 흐름 (example_usage)

### 7-1. 초기화

- **predictor**: MilitaryDiseasePredictor 객체 생성

### 7-2. 샘플 데이터 준비

- **sample_data**: 학습용 병사 데이터 리스트 (딕셔너리들의 리스트)

### 7-3. 모델 학습

- train_model(sample_data) 호출하여 전체 학습 파이프라인 실행

### 7-4. 새 병사 예측

- **new_soldier**: 예측 대상 병사의 데이터 (딕셔너리)
- **result**: predict_diseases(new_soldier) 호출하여 예측 결과 획득

### 7-5. 결과 출력

- result 딕셔너리의 각 요소를 형식에 맞춰 콘솔에 출력

---

## 핵심 데이터 흐름 요약

**원시 데이터 → DataFrame 변환 → 피처 선택 → 결측치/이상치 처리 → 위험도 규칙 적용 → 모델 학습 → 새 데이터 입력 → 전처리 → 예측 → 결과 해석 → 권장사항 생성 → 최종 출력**

학습용 데이터 형식
training_data = [
{
'name': '김철수',
'env_temperature': 34, 'env_humidity': 80, 'env_air_quality': 120,
'body_temperature': 37.2, 'heart_rate': 95, 'oxygen_saturation': 96,
'existing_asthma': 1, 'existing_diabetes': 0, 'existing_hypertension': 0,
'existing_heart_disease': 0, 'existing_respiratory': 0, 'existing_skin_condition': 0, 'existing_allergy': 1,
'age': 23, 'bmi': 22.5, 'stress_level': 6, 'sleep_hours': 7, 'exercise_intensity': 3
},
{
'name': '박영희',
'env_temperature': 28, 'env_humidity': 60, 'env_air_quality': 85,
'body_temperature': 36.5, 'heart_rate': 78, 'oxygen_saturation': 98,
'existing_asthma': 0, 'existing_diabetes': 1, 'existing_hypertension': 1,
'existing_heart_disease': 0, 'existing_respiratory': 0, 'existing_skin_condition': 0, 'existing_allergy': 0,
'age': 25, 'bmi': 24.8, 'stress_level': 4, 'sleep_hours': 8, 'exercise_intensity': 2
}
]

예측용 데이터 형식
new_soldier = {
'name': '이민수',
'env_temperature': 36, 'env_humidity': 85, 'env_air_quality': 110,
'body_temperature': 38.1, 'heart_rate': 105, 'oxygen_saturation': 93,
'existing_asthma': 0, 'existing_diabetes': 1, 'existing_hypertension': 1,
'existing_heart_disease': 0, 'existing_respiratory': 0, 'existing_skin_condition': 0, 'existing_allergy': 0,
'age': 24, 'bmi': 26.0, 'stress_level': 8, 'sleep_hours': 5, 'exercise_intensity': 4
}
