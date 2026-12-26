import { useState } from 'react';
import { Check, Copy, Download } from 'lucide-react';
import appPySource from '../../app.py?raw';
import app1dBackupSource from '../../app_1d_backup.py?raw';
import requirementsSource from '../../requirements.txt?raw';

type FileTab = 'app.py' | 'app_1d_backup.py' | 'requirements.txt';

export function downloadTextFile(filename: string, content: string, mime = 'text/plain;charset=utf-8') {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export function DeployCodePanel() {
  const [activeFile, setActiveFile] = useState<FileTab>('app.py');
  const [copiedFile, setCopiedFile] = useState<FileTab | null>(null);

  const currentCode =
    activeFile === 'app.py'
      ? appPySource
      : activeFile === 'app_1d_backup.py'
        ? app1dBackupSource
        : requirementsSource;
  const lineCount = currentCode.trimEnd().split('\n').length;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(currentCode);
      setCopiedFile(activeFile);
      window.setTimeout(() => setCopiedFile(null), 1800);
    } catch {
      // Fallback copy via textarea
      const ta = document.createElement('textarea');
      ta.value = currentCode;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
      setCopiedFile(activeFile);
      window.setTimeout(() => setCopiedFile(null), 1800);
    }
  };

  return (
    <section className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">
            Streamlit Cloud 배포 파일 (1D/3D 통합 app.py)
          </h2>
          <p className="text-sm text-slate-600 mt-1">
            기존 Main file path(<code className="font-mono text-slate-800">app.py</code>)를 그대로 유지한 채{' '}
            <code className="font-mono text-slate-800">app.py</code>,{' '}
            <code className="font-mono text-slate-800">app_1d_backup.py</code>,{' '}
            <code className="font-mono text-slate-800">requirements.txt</code>를 저장소 루트에 커밋하면
            3D(PyNiteFEA)와 1D(anastruct) 모드를 상단에서 바로 전환해 실행할 수 있습니다.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => downloadTextFile('app.py', appPySource, 'text/x-python;charset=utf-8')}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-slate-900 rounded-md hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            app.py 저장
          </button>
          <button
            type="button"
            onClick={() =>
              downloadTextFile('app_1d_backup.py', app1dBackupSource, 'text/x-python;charset=utf-8')
            }
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            app_1d_backup.py 저장
          </button>
          <button
            type="button"
            onClick={() => downloadTextFile('requirements.txt', requirementsSource)}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            requirements.txt 저장
          </button>
        </div>
      </div>

      <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="flex items-center justify-between gap-4 px-4 py-2.5 bg-slate-50 border-b border-slate-200">
          <div className="flex items-center gap-1 bg-slate-200/70 p-0.5 rounded-md">
            <button
              type="button"
              onClick={() => setActiveFile('app.py')}
              className={`px-3 py-1.5 text-xs font-mono font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeFile === 'app.py'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              app.py
            </button>
            <button
              type="button"
              onClick={() => setActiveFile('app_1d_backup.py')}
              className={`px-3 py-1.5 text-xs font-mono font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeFile === 'app_1d_backup.py'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              app_1d_backup.py
            </button>
            <button
              type="button"
              onClick={() => setActiveFile('requirements.txt')}
              className={`px-3 py-1.5 text-xs font-mono font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeFile === 'requirements.txt'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              requirements.txt
            </button>
          </div>

          <div className="flex items-center gap-4 text-xs text-slate-500">
            <span className="font-mono tabular-nums">{lineCount} lines</span>
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              {copiedFile === activeFile ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-600" />
                  복사됨
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5" />
                  코드 복사
                </>
              )}
            </button>
          </div>
        </div>

        <pre className="p-4 overflow-x-auto text-xs leading-relaxed font-mono text-slate-800 bg-white max-h-[640px] overflow-y-auto">
          <code>{currentCode}</code>
        </pre>
      </div>
    </section>
  );
}
