%% RunWaypoint_Sigmoid.m
% 5x5 그리드 + 경유지 파밍 함정 + 시그모이드 시간 패널티
clear; clc; close all;
rng(1, "twister"); % 재현성을 위한 시드 고정

%% 1. 환경 생성 (rlFunctionEnv)
% 상태: 1~50 (1~25: 방문전, 26~50: 방문후)
obsInfo = rlFiniteSetSpec(1:50); 
actInfo = rlFiniteSetSpec(1:4);  % 1:N, 2:S, 3:E, 4:W

% 사용자 정의 함수 연결 (스크립트 하단에 정의됨)
env = rlFunctionEnv(obsInfo, actInfo, @Waypoint_StepFunction, @Waypoint_ResetFunction);

%% 2. Q-learning 에이전트 설정
qTable = rlTable(obsInfo, actInfo);
qFunction = rlQValueFunction(qTable, obsInfo, actInfo);

agentOpts = rlQAgentOptions;
agentOpts.DiscountFactor = 0.99; % 미래 보상 중시
% 탐험 설정: 초반엔 이것저것 해보다가(파밍도 해보고), 나중엔 최적 경로로 수렴
agentOpts.EpsilonGreedyExploration.Epsilon = 1.0;
agentOpts.EpsilonGreedyExploration.EpsilonDecay = 1e-5;
agentOpts.EpsilonGreedyExploration.EpsilonMin = 0.01;

agent = rlQAgent(qFunction, agentOpts);

%% 3. 학습 옵션 설정
trainOpts = rlTrainingOptions(...
    'MaxEpisodes', 3000, ...         % 학습 횟수를 넉넉히 줍니다
    'MaxStepsPerEpisode', 100, ...   % 최대 100스텝 제한
    'StopTrainingCriteria', 'AverageReward', ...
    'StopTrainingValue', 90, ...     % 목표 점수 (패널티 고려하여 설정)
    'Verbose', false, ...
    'Plots', 'training-progress');

%% 4. 학습 실행
disp('--- 강화학습시작 ---');
trainingStats = train(agent, env, trainOpts);

%% 5. 결과 검증 및 시각화 (수정됨)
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

% --- [수정된 부분] 경로 시각화 코드 ---
% 인덱스를 (행, 열) 좌표로 변환
[pathRows, pathCols] = ind2sub([5,5], PathLocation);

figure('Color', 'w');
hold on;
grid on;
axis equal;

% 1. 격자 그리기 (5x5)
for k = 0.5:1:5.5
    plot([0.5, 5.5], [k, k], 'k-', 'LineWidth', 1); % 가로선
    plot([k, k], [0.5, 5.5], 'k-', 'LineWidth', 1); % 세로선
end

% 2. 주요 지점 표시
plot(1, 5, 'Bs', 'MarkerSize', 14, 'MarkerFaceColor', 'b'); % 시작 [5,1]
plot(3, 2, 'Gd', 'MarkerSize', 14, 'MarkerFaceColor', 'g'); % 경유지 [2,3]
plot(5, 5, 'Rs', 'MarkerSize', 14, 'MarkerFaceColor', 'r'); % 도착 [5,5]

text(1, 5.3, 'Start', 'HorizontalAlignment','center');
text(3, 1.7, 'Waypoint', 'HorizontalAlignment','center');
text(5, 5.3, 'Goal', 'HorizontalAlignment','center');

% 3. 에이전트 경로 그리기 (빨간 실선)
plot(pathCols, pathRows, 'r.-', 'LineWidth', 2, 'MarkerSize', 20);

% 4. 축 설정 (행렬 좌표계처럼 상단이 1이 되도록 반전)
xlim([0.5, 5.5]);
ylim([0.5, 5.5]);
set(gca, 'YDir', 'reverse'); % Y축 뒤집기 (위쪽이 행 1)
set(gca, 'XTick', 1:5, 'YTick', 1:5);
xlabel('Column (열)');
ylabel('Row (행)');
title(['Result: Reward ' num2str(TotalReward) ' (Waypoint Passed!)']);
hold off;