(() => {
    const status = document.getElementById('detectStatus');
    const button = document.getElementById('detectButton');
    const player = document.getElementById('detectResult');
    const fileInput = document.getElementById('detectFile');
    const uploadZone = document.getElementById('uploadZone');
    const measure = document.getElementById('detectMeasure');
    const measurementResult = document.getElementById('detectMeasurementResult');
    measure?.addEventListener('change', () => {
      document.getElementById('detectMeasurementFields').hidden = !measure.checked;
      document.getElementById('detectLabels').required = measure.checked;
    });
    function updateFileName() {
      document.getElementById('uploadFileName').textContent = fileInput.files[0]?.name || 'Chọn hoặc kéo video vào đây';
      const preview = document.getElementById('detectPreview');
      if (preview) {
        if (preview.dataset.url) URL.revokeObjectURL(preview.dataset.url);
        preview.hidden = !fileInput.files[0];
        if (fileInput.files[0]) {
          preview.src = URL.createObjectURL(fileInput.files[0]); preview.dataset.url = preview.src;
        } else {preview.removeAttribute('src'); preview.load();}
      }
    }
    fileInput.addEventListener('change', updateFileName);
    uploadZone.addEventListener('dragover', event => {event.preventDefault(); uploadZone.classList.add('dragging');});
    uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('dragging'));
    uploadZone.addEventListener('drop', event => {
      event.preventDefault(); uploadZone.classList.remove('dragging');
      if (event.dataTransfer.files.length) {
        const transfer = new DataTransfer(); transfer.items.add(event.dataTransfer.files[0]);
        fileInput.files = transfer.files; updateFileName();
      }
    });
    function setStage(state) {
      const active = state === 'completed' ? 2 : state === 'running' ? 1 : 0;
      ['stepUpload','stepAnalyze','stepReview'].forEach((id, index) => {
        const step = document.getElementById(id);
        step.classList.toggle('current', index === active); step.classList.toggle('done', index < active);
        if (index === active) step.setAttribute('aria-current','step'); else step.removeAttribute('aria-current');
      });
      status.dataset.state = state;
      button.setAttribute('aria-busy', ['running','uploading'].includes(state) ? 'true' : 'false');
    }
    let timer;
    async function poll() {
      try {
        const response = await fetch('/api/detection', {cache:'no-store'});
        const job = await response.json();
        if (job.status === 'idle') return;
        setStage(job.status);
        button.disabled = ['uploading','running'].includes(job.status);
        status.textContent = ['running','uploading'].includes(job.status) ? (measure ? 'Đang xử lý video và đo chỉ số…' : 'AI đang quan sát… Các cảnh báo sẽ được cập nhật bên dưới.') :
          job.status === 'completed' ? (measure ? 'Đã xử lý xong. Xem video kết quả và báo cáo đo bên dưới.' : 'Đã phân tích xong. Xem video kết quả và các clip cảnh báo bên dưới.') :
          'Phân tích thất bại: ' + (job.error || 'Lỗi không xác định');
        if (job.status === 'completed' && player.dataset.job !== job.id) {
          player.src = job.video; player.dataset.job = job.id; player.style.display = 'block';
        }
        if (measurementResult && job.status === 'completed' && job.measurement && measurementResult.dataset.job !== job.id) {
          const reportResponse = await fetch(job.measurement + '/summary.json', {cache:'no-store'});
          if (!reportResponse.ok) throw new Error('Không tải được báo cáo đo video');
          const result = await reportResponse.json();
          const s = result.summary;
          const format = value => value == null ? '—' : Number(value).toFixed(2);
          const text = document.createElement('p');
          text.textContent = `Đo video ghi sẵn: phát hiện ${s.detected_fight_trials}/${s.fight_trials} đoạn Fight; bỏ sót ${s.missed_fight_trials}; báo giả ${format(s.false_alerts_per_hour)}/giờ NonFight; độ trễ theo video ${format(s.alert_latency_mean_seconds)} s; FPS xử lý ${format(s.pipeline_fps)}.`;
          measurementResult.replaceChildren(text);
          for (const [name, title] of [['report.md','Báo cáo'],['summary.json','JSON'],['frames.csv','CSV frame'],['labels.json','Nhãn'],['config.json','Cấu hình']]) {
            const link = document.createElement('a'); link.href = job.measurement + '/' + name;
            link.textContent = title; link.download = ''; link.style.marginRight = '16px'; measurementResult.append(link);
          }
          for (const warning of s.warnings) {
            const p = document.createElement('p'); p.textContent = warning; measurementResult.append(p);
          }
          measurementResult.hidden = false; measurementResult.dataset.job = job.id;
        }
        if (['running','uploading'].includes(job.status)) timer = setTimeout(poll, 2000);
      } catch (error) {status.textContent = 'Không kết nối được máy chủ: ' + error.message; button.disabled = false; setStage('failed');}
    }
    document.getElementById('detectForm').addEventListener('submit', async event => {
      event.preventDefault(); clearTimeout(timer); button.disabled = true;
      setStage('uploading');
      player.pause(); player.style.display = 'none'; status.textContent = 'Đang tải video lên…';
      if (measurementResult) {measurementResult.hidden = true; delete measurementResult.dataset.job;}
      try {
        const file = document.getElementById('detectFile').files[0];
        if (!file || file.size > 1024**3) throw new Error('Hãy chọn video tối đa 1 GB.');
        const model = document.getElementById('detectModel').value;
        const headers = {};
        if (measure?.checked) {
          const labels = document.getElementById('detectLabels').value.trim();
          if (!labels || JSON.stringify(labels).length > 8192) throw new Error('Nhập nhãn theo từng đoạn, tối đa 8 KB.');
          headers['X-Video-Labels'] = JSON.stringify(labels);
        }
        const profile = measure?.checked ? document.getElementById('detectProfile').value : 'original';
        const response = await fetch('/api/detection?model=' + model + '&profile=' + profile, {method:'POST', headers, body:file});
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || 'Không thể bắt đầu phân tích');
        await poll();
      } catch (error) {status.textContent = error.message; button.disabled = false; setStage('failed');}
    });
    poll();
  })();
