/* HireSmart AI — Interactive Frontend Helpers */

const HireSmart = (() => {
    /** Display a polished non-blocking toast notification. */
    function toast(message, type = 'success') {
        let container = document.getElementById('hsToastContainer');
        if (!container) {
            container = document.createElement('div');
            container.id = 'hsToastContainer';
            container.className = 'hs-toast-container';
            document.body.appendChild(container);
        }

        const iconMap = {
            success: 'bi-check-circle-fill text-success',
            danger: 'bi-exclamation-circle-fill text-danger',
            warning: 'bi-exclamation-triangle-fill text-warning',
            info: 'bi-info-circle-fill text-primary',
        };

        const el = document.createElement('div');
        el.className = 'hs-card px-3 py-2 d-flex align-items-center gap-2 shadow';
        el.style.minWidth = '260px';
        el.style.maxWidth = '400px';
        el.style.fontSize = '0.86rem';
        el.innerHTML = `
            <i class="bi ${iconMap[type] || iconMap.info} fs-5"></i>
            <span class="flex-grow-1">${escapeHtml(message)}</span>
            <button type="button" class="btn-close btn-close-sm" aria-label="Close"></button>
        `;
        el.querySelector('.btn-close').addEventListener('click', () => el.remove());
        container.appendChild(el);
        setTimeout(() => el.remove(), 4800);
    }

    /** Safely escape user text before inserting into HTML strings. */
    function escapeHtml(str) {
        return String(str ?? '')
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#039;');
    }

    /** Format file size in human readable units. */
    function formatBytes(bytes) {
        if (bytes < 1024) return `${bytes} B`;
        if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
        return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
    }

    /** Bind mobile sidebar drawer toggles. */
    function initSidebar() {
        const sidebar = document.getElementById('hsSidebar');
        const backdrop = document.getElementById('hsSidebarBackdrop');
        const toggleBtn = document.getElementById('hsSidebarToggle');
        if (!sidebar || !toggleBtn || !backdrop) return;

        const close = () => {
            sidebar.classList.remove('open');
            backdrop.classList.remove('show');
        };
        toggleBtn.addEventListener('click', () => {
            sidebar.classList.toggle('open');
            backdrop.classList.toggle('show');
        });
        backdrop.addEventListener('click', close);
    }

    /** Load sample demo data via API and navigate/reload cleanly. */
    async function loadDemoData(buttonEl) {
        const originalHtml = buttonEl.innerHTML;
        buttonEl.disabled = true;
        buttonEl.innerHTML = `<span class="spinner-border spinner-border-sm me-1"></span> Loading demo...`;
        try {
            const res = await fetch('/api/load-demo-data', {
                method: 'POST',
                headers: { 'X-Requested-With': 'XMLHttpRequest' },
            });
            const data = await res.json();
            if (!res.ok || !data.ok) {
                throw new Error(data.error || 'Failed to load demo data.');
            }
            toast(data.message, 'success');
            setTimeout(() => {
                window.location.href = `/rankings?job_id=${data.job_id}`;
            }, 650);
        } catch (err) {
            toast(err.message, 'danger');
            buttonEl.disabled = false;
            buttonEl.innerHTML = originalHtml;
        }
    }

    /** Confirm delete actions using clean native prompt wrapper. */
    function initConfirmForms() {
        document.querySelectorAll('form[data-confirm]').forEach((form) => {
            form.addEventListener('submit', (e) => {
                const msg = form.getAttribute('data-confirm') || 'Are you sure?';
                if (!window.confirm(msg)) {
                    e.preventDefault();
                }
            });
        });
    }

    const THEME_STORAGE_KEY = 'hs-theme';
    const mediaQuery = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;

    /** Read saved theme preference: 'light', 'dark', or 'system'. */
    function getThemePreference() {
        try {
            const saved = localStorage.getItem(THEME_STORAGE_KEY);
            if (saved === 'light' || saved === 'dark' || saved === 'system') return saved;
        } catch (e) {}
        return 'system';
    }

    /** Resolve 'system' preference to 'light' or 'dark'. */
    function resolveTheme(pref) {
        if (pref === 'light' || pref === 'dark') return pref;
        return mediaQuery && mediaQuery.matches ? 'dark' : 'light';
    }

    /** Sync Chart.js global defaults and live chart instances to active CSS tokens. */
    function syncChartsWithTheme() {
        if (typeof Chart === 'undefined') return;
        const styles = getComputedStyle(document.documentElement);
        const tickColor = styles.getPropertyValue('--hs-chart-tick').trim() || '#486157';
        const gridColor = styles.getPropertyValue('--hs-chart-grid').trim() || '#eaf1ed';
        const tooltipBg = styles.getPropertyValue('--hs-tooltip-bg').trim() || '#0b2b21';
        const sliceBorder = styles.getPropertyValue('--hs-chart-slice-border').trim() || '#ffffff';

        Chart.defaults.font.family = "'Plus Jakarta Sans', 'Inter', system-ui, sans-serif";
        Chart.defaults.color = tickColor;
        Chart.defaults.plugins.tooltip.backgroundColor = tooltipBg;
        Chart.defaults.plugins.tooltip.padding = 10;
        Chart.defaults.plugins.tooltip.cornerRadius = 10;
        Chart.defaults.plugins.tooltip.titleFont = { weight: '700', size: 12 };
        Chart.defaults.plugins.tooltip.bodyFont = { size: 12 };

        Object.values(Chart.instances || {}).forEach((chart) => {
            if (chart.options?.scales) {
                Object.values(chart.options.scales).forEach((scale) => {
                    if (scale.ticks) scale.ticks.color = tickColor;
                    if (scale.grid && scale.grid.display !== false) {
                        scale.grid.color = gridColor;
                    }
                });
            }
            if (chart.options?.plugins?.legend?.labels) {
                chart.options.plugins.legend.labels.color = tickColor;
            }
            if (chart.options?.plugins?.tooltip) {
                chart.options.plugins.tooltip.backgroundColor = tooltipBg;
            }
            if (chart.config?.type === 'doughnut' || chart.config?.type === 'pie') {
                (chart.data?.datasets || []).forEach((ds) => {
                    ds.borderColor = sliceBorder;
                });
            }
            chart.update('none');
        });
    }

    /** Apply preference to DOM attributes, button states, and live charts. */
    function applyTheme(pref) {
        const resolved = resolveTheme(pref);
        document.documentElement.setAttribute('data-theme-preference', pref);
        document.documentElement.setAttribute('data-theme', resolved);
        document.documentElement.setAttribute('data-bs-theme', resolved);

        document.querySelectorAll('[data-theme-option]').forEach((btn) => {
            const isActive = btn.getAttribute('data-theme-option') === pref;
            btn.classList.toggle('active', isActive);
            btn.setAttribute('aria-pressed', String(isActive));
        });

        syncChartsWithTheme();
    }

    /** Persist and apply a new theme preference. */
    function setTheme(pref) {
        const valid = (pref === 'light' || pref === 'dark' || pref === 'system') ? pref : 'system';
        try {
            localStorage.setItem(THEME_STORAGE_KEY, valid);
        } catch (e) {}
        applyTheme(valid);
    }

    /** Bind Light / Dark / System switcher buttons and OS preference listener. */
    function initThemeSwitcher() {
        applyTheme(getThemePreference());
        document.querySelectorAll('[data-theme-option]').forEach((btn) => {
            btn.addEventListener('click', () => {
                setTheme(btn.getAttribute('data-theme-option'));
            });
        });
        if (mediaQuery) {
            const onChange = () => {
                if (getThemePreference() === 'system') {
                    applyTheme('system');
                }
            };
            if (typeof mediaQuery.addEventListener === 'function') {
                mediaQuery.addEventListener('change', onChange);
            } else if (typeof mediaQuery.addListener === 'function') {
                mediaQuery.addListener(onChange);
            }
        }
    }

    /** Global Chart.js green-and-white/dark visual defaults. */
    function initChartDefaults() {
        syncChartsWithTheme();
    }

    document.addEventListener('DOMContentLoaded', () => {
        initThemeSwitcher();
        initSidebar();
        initConfirmForms();
        initChartDefaults();

        // Bind demo loader buttons if present
        document.querySelectorAll('[data-load-demo]').forEach((btn) => {
            btn.addEventListener('click', () => loadDemoData(btn));
        });

        // Re-sync charts created inside page-level DOMContentLoaded handlers
        setTimeout(syncChartsWithTheme, 80);
    });

    return { toast, escapeHtml, formatBytes, loadDemoData, setTheme, getThemePreference };
})();
