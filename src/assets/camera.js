(() => {
    const stream = document.getElementById('cameraStream');
    const placeholder = document.getElementById('cameraPlaceholder');
    const status = document.getElementById('cameraStatus');
    const start = document.getElementById('cameraStart');
    const stop = document.getElementById('cameraStop');
    const badge = document.getElementById('cameraBadge');
    let timer;
    function renderCamera(state) {
      const busy = ['starting','running','stopping'].includes(state.status);
      start.disabled = busy; stop.disabled = !busy || state.status === 'stopping';
      ['cameraSource','cameraModel','cameraThreshold','cameraWindow','cameraMeasure','cameraM3Profile','cameraAlertHold'].forEach(id => {
        const input = document.getElementById(id);
        if (input) input.disabled = busy;
      });
      if (busy) {
        document.getElementById('cameraModel').value = state.model;
        document.getElementById('cameraSource').value = String(state.source);
        if (state.m3_profile != null) document.getElementById("cameraM3Profile").value = state.m3_profile;
        if (state.alert_hold != null) document.getElementById("cameraAlertHold").value = state.alert_hold;
        if (state.window_seconds != null) document.getElementById('cameraWindow').value = state.window_seconds;
      }
      const labels = {starting:'Đang khởi động',running:'Đang quan sát',stopping:'Đang dừng',stopped:'Đã tắt',failed:'Cần kiểm tra'};
      badge.textContent = state.active ? '⚑ Cảnh báo đánh nhau' : state.pending ? 'Đang xác nhận' : labels[state.status] || state.status;
      badge.className = 'badge ' + (state.active ? 'badge-critical' : state.pending ? 'badge-high' : state.status === 'running' ? 'badge-true' : 'badge-false');
      if (state.status === 'running') {
        if (!stream.getAttribute('src')) stream.src = '/api/camera/stream?t=' + Date.now();
        stream.hidden = false; placeholder.hidden = true;
        if (!state.ready) {
          status.textContent = state.model === 'm3'
            ? 'Đang lấy cửa sổ M3 mới: ' + (state.window_coverage || 0).toFixed(1) + '/' + (state.window_seconds || 5) + ' giây…'
            : 'Đang chờ dự đoán mới từ camera…';
        } else if (state.active) {
          status.textContent = 'Phát hiện đánh nhau. Đang lưu clip bằng chứng.';
        } else if (state.pending) {
          status.textContent = 'Đang xác nhận: ' + (state.confirmation_count || 0) + '/' + (state.min_alert_predictions || 3)
            + ' dự đoán mới · ' + (state.confirmation_elapsed || 0).toFixed(1) + '/' + (state.alert_hold || 0).toFixed(1) + ' giây.';
        } else {
          status.textContent = 'Đang quan sát · Ngưỡng ' + (state.threshold * 100).toFixed(1) + '%'
            + (state.latest_score == null ? '' : ' · Điểm mới nhất ' + (state.latest_score * 100).toFixed(1) + '%');
        }
      } else {
        stream.removeAttribute('src'); stream.hidden = true; placeholder.hidden = false;
        status.textContent = state.status === 'failed' ? 'Không thể chạy camera: ' + state.error : state.status === 'starting' ? 'Đang tải model và mở camera…' : state.status === 'stopping' ? 'Đang dừng và hoàn tất clip bằng chứng…' : 'Camera đã tắt. Bạn có thể bắt đầu phiên mới.';
      }
      document.getElementById('cameraScore').textContent = state.status === 'running' && state.ready ? (state.score * 100).toFixed(1) + '%' : '—';
      document.getElementById('cameraFps').textContent = state.status === 'running' ? state.fps.toFixed(1) + ' FPS' : '—';
      status.dataset.state = state.status;
    }
    async function pollCamera() {
      clearTimeout(timer);
      try {
        const response = await fetch('/api/camera', {cache:'no-store'});
        if (!response.ok) throw new Error('Không đọc được trạng thái camera');
        renderCamera(await response.json());
        await pollMeasurement();
      } catch (error) {
        stream.removeAttribute('src'); stream.hidden = true; placeholder.hidden = false;
        status.textContent = 'Mất kết nối máy chủ. Kiểm tra dashboard trước khi thử lại.';
      } finally {timer = setTimeout(pollCamera, 1000);}
    }
    async function control(action, payload) {
      clearTimeout(timer); start.disabled = true; stop.disabled = true;
      try {
        const response = await fetch('/api/camera/' + action, {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload || {})});
        const state = await response.json();
        if (!response.ok) throw new Error(state.error || 'Không thực hiện được thao tác');
        renderCamera(state); timer = setTimeout(pollCamera, 500);
      } catch (error) {
        await pollCamera(); status.textContent = error.message;
      }
    }
    document.getElementById('cameraForm').addEventListener('submit', event => {
      event.preventDefault();
      const threshold = document.getElementById('cameraThreshold').value;
      const hold = document.getElementById('cameraAlertHold').value;
      control('start', {source:Number(document.getElementById('cameraSource').value),model:document.getElementById('cameraModel').value,threshold:threshold === '' ? null : Number(threshold),window_seconds:Number(document.getElementById('cameraWindow').value),measure:document.getElementById('cameraMeasure')?.checked === true,m3_profile:document.getElementById('cameraM3Profile').value,alert_hold:hold === '' ? null : Number(hold)});
    });
    stop.addEventListener('click', () => control('stop'));
    document.getElementById('cameraM3Profile').addEventListener('change', () => {document.getElementById('cameraAlertHold').value = '';});
    async function pollMeasurement() {
      if (!document.getElementById('cameraMeasurementPanel')) return;
      const response = await fetch('/api/camera/measurement', {cache:'no-store'});
      if (!response.ok) return;
      const measurement = await response.json();
      document.getElementById('cameraMeasurementPanel').hidden = !measurement;
      if (!measurement) return;
      if (measurement.status === 'running') document.getElementById('cameraMeasure').checked = true;
      const s = measurement.summary;
      const fmt = v => v == null ? 'Chưa có' : Number(v).toFixed(3);
      document.getElementById('cameraLabelStatus').textContent = 'Nhãn hiện tại: ' + measurement.label;
      document.getElementById('cameraMeasurementStats').textContent = [
        'Cấu hình: ' + (measurement.config?.m3_profile || 'original') + ' · xác nhận: ' + (measurement.config?.runtime?.alert_hold ?? measurement.config?.alert_hold ?? '—') + ' giây',
        'FPS xử lý: ' + fmt(s.pipeline_fps),
        'NonFight: ' + fmt(s.labeled_seconds.NonFight) + ' giây',
        'Fight phát hiện / thử nghiệm: ' + s.detected_fight_trials + '/' + s.fight_trials,
        'Trễ cảnh báo TB / P95: ' + fmt(s.alert_latency_mean_seconds) + ' / ' + fmt(s.alert_latency_p95_seconds) + ' giây',
        'Cảnh báo giả: ' + s.false_alert_events + ' · mỗi giờ NonFight: ' + fmt(s.false_alerts_per_hour),
        'Thư mục: ' + measurement.directory,
        ...s.warnings
      ].join('\n');
      document.getElementById('cameraMeasurementDownloads').hidden = measurement.status === 'running';
      document.querySelectorAll('[data-camera-label]').forEach(button => button.disabled = measurement.status !== 'running');
    }
    document.querySelectorAll('[data-camera-label]').forEach(button => button.addEventListener('click', async () => {
      try {
        const response = await fetch('/api/camera/label', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({label:button.dataset.cameraLabel,note:document.getElementById('cameraTrialNote').value})});
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || 'Không gán được nhãn');
        await pollMeasurement();
      } catch(error) {document.getElementById('cameraLabelStatus').textContent = error.message;}
    }));
    pollCamera();
  })();
