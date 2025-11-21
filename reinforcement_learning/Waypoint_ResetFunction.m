function [InitialObservation, LoggedSignals] = Waypoint_ResetFunction()
    % 시작 위치 [5, 1]
    startLocIdx = sub2ind([5,5], 5, 1);
    visitStatus = 0;
    startStateIdx = startLocIdx + (visitStatus * 25);
    
    InitialObservation = startStateIdx;
    
    % 상태와 함께 'StepCount'를 0으로 초기화
    LoggedSignals.State = startStateIdx;
    LoggedSignals.StepCount = 0; 
end