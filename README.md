# 🤖 5x5 Grid World: Waypoint Navigation with Sparse Rewards

> **Project:** 경유지를 기억하고 찾아가는 순수 강화학습(Pure RL) 에이전트 구현

이 프로젝트는 5x5 격자 환경에서 에이전트가 **반드시 경유지(Waypoint)를 통과한 후** 목표 지점(Goal)에 도달하도록 Q-learning을 통해 학습시키는 MATLAB 예제입니다. 

기존의 **Reward Shaping(중간 보상 힌트)** 방식을 제거하고, 오직 최종 성공 여부로만 학습하는 **희소 보상(Sparse Reward)** 방식을 채택하여 강화학습의 본질적인 탐험 능력을 검증합니다.

---

## 1. 환경 및 문제 정의 (Environment & Problem)

### 🗺️ 맵 구성 (Map Configuration)
* **Grid Size:** 5x5 (총 25개 위치)
* **Start (출발):** `[5, 1]` (좌측 하단, 파란색)
* **Waypoint (경유지):** `[2, 3]` (중앙 상단, 초록색)
* **Goal (도착):** `[5, 5]` (우측 하단, 빨간색)

### 🧠 상태 공간 확장 (State Space Expansion)
에이전트가 "과거에 경유지를 방문했는지"를 기억해야 하므로, 물리적 위치 상태에 방문 여부를 결합하여 상태 공간을 2배로 확장했습니다.

* **총 상태 수:** 50개
    * **State 1 ~ 25:** 경유지 방문 **전** (Ticket X)
    * **State 26 ~ 50:** 경유지 방문 **후** (Ticket O)
    * *수식:* `State_Index = Location_Index + (Visit_Status * 25)`

---

## 2. 보상 설계 (Reward Logic: Sparse Reward)

이 프로젝트의 핵심은 **"중간 힌트(Shaping) 없음"**입니다. 에이전트는 경유지에 도착해도 즉각적인 보상을 받지 않으며, 오직 모든 조건을 만족하고 목표에 도달했을 때만 보상을 받습니다.

| 상황 (Condition) | 보상 (Reward) | 설명 (Description) |
| :--- | :---: | :--- |
| **일반 이동** | `-0.1` | 최단 경로 유도를 위한 최소 비용 |
| **경유지 도착** | **`-0.1`** | **보상 없음.** 단지 내부 상태(방문 여부)만 변경됨 |
| **도착 (방문 X)** | `0` | **실패.** (도착했지만 미션 실패이므로 점수 없음) |
| **도착 (방문 O)** | **`+100`** | **성공.** 유일한 양의 보상 (Sparse Reward) |

---

## 3. 소스 코드 (Source Code)

이 프로젝트는 크게 3개의 파일로 구성됩니다: 메인 실행 스크립트, 스텝 함수, 리셋 함수.

### 📄 1. 메인 실행 스크립트 (`trainWaypointAgent_Stateful.m`)
환경을 설정하고 Q-Learning 에이전트를 학습시킨 뒤, 결과를 시각화합니다. 희소 보상 문제를 해결하기 위해 충분한 에피소드와 느린 탐험 감소율(`EpsilonDecay`)을 설정했습니다.

```matlab
%% RunWaypoint_Sparse.m
% 5x5 그리드 + 경유지 미션 (희소 보상 버전)
clear; clc; close all;
rng(1, "twister"); % 재현성을 위한 시드 고정

%% 1. 환경 생성 (rlFunctionEnv)
% 상태: 1~50 (1~25: 방문전, 26~50: 방문후)
obsInfo = rlFiniteSetSpec(1:50); 
actInfo = rlFiniteSetSpec(1:4);  % 1:N, 2:S, 3:E, 4:W

% 사용자 정의 함수 연결
env = rlFunctionEnv(obsInfo, actInfo, @Waypoint_StepFunction, @Waypoint_ResetFunction);

%% 2. Q-learning 에이전트 설정
qTable = rlTable(obsInfo, actInfo);
qFunction = rlQValueFunction(qTable, obsInfo, actInfo);

agentOpts = rlQAgentOptions;
agentOpts.DiscountFactor = 0.99; % 미래 보상 중시
% 탐험 설정: 초반엔 이것저것 해보다가, 나중엔 최적 경로로 수렴
% 희소 보상이므로 EpsilonDecay를 매우 낮게 잡아 오랫동안 탐험 유도
agentOpts.EpsilonGreedyExploration.Epsilon = 1.0;
agentOpts.EpsilonGreedyExploration.EpsilonDecay = 1e-5;
agentOpts.EpsilonGreedyExploration.EpsilonMin = 0.01;

agent = rlQAgent(qFunction, agentOpts);

%% 3. 학습 옵션 설정
trainOpts = rlTrainingOptions(...
    'MaxEpisodes', 3000, ...         % 학습 횟수를 넉넉히 줍니다
    'MaxStepsPerEpisode', 100, ...   % 최대 100스텝 제한
    'StopTrainingCriteria', 'AverageReward', ...
    'StopTrainingValue', 90, ...     % 목표 점수 (+100에 근접)
    'Verbose', false, ...
    'Plots', 'training-progress');

%% 4. 학습 실행
disp('--- 강화학습 시작 (Sparse Reward) ---');
trainingStats = train(agent, env, trainOpts);

%% 5. 결과 검증 및 시각화
disp('--- 학습된 정책 시뮬레이션 ---');
simOpts = rlSimulationOptions('MaxSteps', 100);
experience = sim(env, agent, simOpts);

TotalReward = sum(experience.Reward.Data);

% 관측 데이터 추출 (필드명 자동 탐지)
obsStruct = experience.Observation;
fNames = fieldnames(obsStruct);
actualObsData = obsStruct.(fNames{1});
PathIndices = actualObsData.Data;

% 1~50 상태 인덱스를 1~25 위치 인덱스로 변환
PathLocation = mod(PathIndices(:) - 1, 25) + 1; 

disp(['최종 누적 보상: ', num2str(TotalReward)]);
disp(['총 이동 횟수: ', num2str(length(PathLocation)-1)]);
disp('경로 (위치 인덱스):');
disp(PathLocation');

% --- 경로 시각화 코드 ---
[pathRows, pathCols] = ind2sub([5,5], PathLocation);

figure('Color', 'w');
hold on; grid on; axis equal;

% 1. 격자 그리기
for k = 0.5:1:5.5
    plot([0.5, 5.5], [k, k], 'k-', 'LineWidth', 1);
    plot([k, k], [0.5, 5.5], 'k-', 'LineWidth', 1);
end

% 2. 주요 지점 표시
plot(1, 5, 'Bs', 'MarkerSize', 14, 'MarkerFaceColor', 'b'); % Start
plot(3, 2, 'Gd', 'MarkerSize', 14, 'MarkerFaceColor', 'g'); % Waypoint
plot(5, 5, 'Rs', 'MarkerSize', 14, 'MarkerFaceColor', 'r'); % Goal

text(1, 5.3, 'Start', 'HorizontalAlignment','center');
text(3, 1.7, 'Waypoint', 'HorizontalAlignment','center');
text(5, 5.3, 'Goal', 'HorizontalAlignment','center');

% 3. 에이전트 경로 그리기
plot(pathCols, pathRows, 'r.-', 'LineWidth', 2, 'MarkerSize', 20);

xlim([0.5, 5.5]); ylim([0.5, 5.5]);
set(gca, 'YDir', 'reverse');
set(gca, 'XTick', 1:5, 'YTick', 1:5);
xlabel('Column (열)'); ylabel('Row (행)');
title(['Result: Reward ' num2str(TotalReward) ' (Waypoint Passed!)']);
hold off;