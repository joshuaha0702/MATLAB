function [NextObs, Reward, IsDone, LoggedSignals] = Waypoint_StepFunction(Action, LoggedSignals)
    % 1. 스텝/상태/이동 계산 (기존과 동일)
    LoggedSignals.StepCount = LoggedSignals.StepCount + 1;
    CurrentStateIdx = LoggedSignals.State;
    nLocs = 25;
    visitStatus = double(CurrentStateIdx > nLocs); 
    locIdx = CurrentStateIdx - (visitStatus * nLocs);
    [r, c] = ind2sub([5, 5], locIdx);
    
    r2 = r; c2 = c;
    switch Action
        case 1, r2 = r - 1; case 2, r2 = r + 1;
        case 3, c2 = c + 1; case 4, c2 = c - 1;
    end
    r2 = max(1, min(5, r2)); c2 = max(1, min(5, c2));
    nextLocIdx = sub2ind([5, 5], r2, c2);
    
    % -------------------------------------------------------
    % 4. [순수 강화학습] 희소 보상 (Sparse Reward)
    % - 중간 힌트(경유지 점수) 없음
    % - 벌금 로직 없음
    % - 오직 "미션 컴플리트" 일 때만 점수 발생
    % -------------------------------------------------------
    goalLocIdx = sub2ind([5,5], 5, 5);
    waypointLocIdx = sub2ind([5,5], 2, 3);
    
    BaseReward = -0.1; % 최소한의 이동 비용 (최단거리 유도용)
    IsDone = false;
    nextVisitStatus = visitStatus;
    
    if nextLocIdx == goalLocIdx
        if visitStatus == 1
            % [대성공] 경유지 방문 상태로 도착!
            BaseReward = +100; % 유일한 큰 보상
            IsDone = true;
        else
            % [실패] 그냥 도착 -> 보상 없음 (0), 그냥 끝남.
            % 에이전트는 "어? 도착했는데 왜 점수가 없지?" 하고 당황함.
            BaseReward = 0; 
            IsDone = true; 
        end
        
    elseif nextLocIdx == waypointLocIdx && visitStatus == 0
        % [경유지 방문]
        % ★중요: 여기서 점수(+20)를 주지 않습니다! 
        % 그냥 "상태"만 바뀝니다. 에이전트는 아직 자기가 잘했는지 모릅니다.
        BaseReward = -0.1; 
        nextVisitStatus = 1; 
    end
    
    Reward = BaseReward;
    
    % 5. 상태 업데이트
    NextStateIdx = nextLocIdx + (nextVisitStatus * nLocs);
    NextObs = NextStateIdx;
    LoggedSignals.State = NextStateIdx;
end