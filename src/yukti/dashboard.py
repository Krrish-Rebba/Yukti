"""Local interactive visualization dashboard for the Yukti Epistemic Governance System.

Serves a zero-dependency, local-first web UI on http://localhost:<port> showcasing:
- Hardware resource envelope (RTX 3050 4GB VRAM ceiling, 20GB disk headroom)
- Epistemic triage & knowledge lifecycle (working vs long-term memory, trust scores, flags)
- Append-only audit trail with cryptographic hashes and decision timestamps
- Continual learning model registry, benchmark retention gates, promotion, and rollback
- Versioned governance policies catalog
"""

from __future__ import annotations

import json
import socketserver
import threading
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

from .policy import load_policies
from .registry import ModelRegistry
from .store import Store
from .trainer import check_resource_envelope


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Yukti — Governed Continual Learning Dashboard</title>
  <style>
    :root {
      --bg-dark: #0B0F19;
      --card-bg: #141C2D;
      --card-border: #2D3C5A;
      --card-hover: #1E293B;
      --text-main: #F8FAFC;
      --text-muted: #94A3B8;
      --cyan: #00F2FE;
      --blue: #38BDF8;
      --emerald: #10B981;
      --amber: #F59E0B;
      --rose: #F43F5E;
      --purple: #A855F7;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; }
    body { background: var(--bg-dark); color: var(--text-main); min-height: 100vh; display: flex; flex-direction: column; }
    header { background: #0E1626; border-bottom: 1px solid var(--card-border); padding: 1rem 2rem; display: flex; justify-content: space-between; align-items: center; }
    .brand { display: flex; align-items: center; gap: 0.75rem; }
    .brand h1 { font-size: 1.4rem; font-weight: 700; letter-spacing: -0.5px; background: linear-gradient(135deg, var(--cyan), var(--blue)); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    .brand span { font-size: 0.8rem; background: rgba(0, 242, 254, 0.15); color: var(--cyan); border: 1px solid rgba(0, 242, 254, 0.3); padding: 2px 8px; border-radius: 12px; font-weight: 600; }
    .nav-tabs { display: flex; gap: 0.5rem; background: #070B13; padding: 4px; border-radius: 8px; border: 1px solid var(--card-border); }
    .nav-tab { background: transparent; border: none; color: var(--text-muted); padding: 6px 14px; border-radius: 6px; cursor: pointer; font-size: 0.85rem; font-weight: 600; transition: all 0.2s; }
    .nav-tab.active { background: var(--card-bg); color: var(--text-main); box-shadow: 0 2px 8px rgba(0,0,0,0.4); }
    main { flex: 1; padding: 2rem; max-width: 1400px; margin: 0 auto; width: 100%; }
    .tab-content { display: none; }
    .tab-content.active { display: block; }
    .grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 1.25rem; margin-bottom: 2rem; }
    .card { background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 12px; padding: 1.25rem; box-shadow: 0 4px 12px rgba(0,0,0,0.2); }
    .card-title { font-size: 0.8rem; text-transform: uppercase; color: var(--text-muted); font-weight: 700; letter-spacing: 0.5px; margin-bottom: 0.5rem; }
    .card-value { font-size: 1.8rem; font-weight: 700; color: var(--text-main); display: flex; align-items: baseline; gap: 0.5rem; }
    .card-sub { font-size: 0.8rem; color: var(--text-muted); margin-top: 0.4rem; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: 0.75rem; font-weight: 600; }
    .badge-emerald { background: rgba(16, 185, 129, 0.15); color: var(--emerald); border: 1px solid rgba(16, 185, 129, 0.3); }
    .badge-amber { background: rgba(245, 158, 11, 0.15); color: var(--amber); border: 1px solid rgba(245, 158, 11, 0.3); }
    .badge-rose { background: rgba(244, 63, 94, 0.15); color: var(--rose); border: 1px solid rgba(244, 63, 94, 0.3); }
    .badge-blue { background: rgba(56, 189, 248, 0.15); color: var(--blue); border: 1px solid rgba(56, 189, 248, 0.3); }
    .badge-purple { background: rgba(168, 85, 247, 0.15); color: var(--purple); border: 1px solid rgba(168, 85, 247, 0.3); }
    .progress-bar-wrap { background: #0B0F19; border-radius: 6px; height: 8px; width: 100%; overflow: hidden; margin-top: 0.5rem; }
    .progress-bar-fill { height: 100%; background: linear-gradient(90deg, var(--cyan), var(--blue)); border-radius: 6px; }
    table { width: 100%; border-collapse: collapse; text-align: left; font-size: 0.85rem; margin-top: 1rem; }
    th { background: #0E1626; padding: 0.75rem 1rem; color: var(--text-muted); font-weight: 600; border-bottom: 1px solid var(--card-border); }
    td { padding: 0.75rem 1rem; border-bottom: 1px solid rgba(45, 60, 90, 0.5); vertical-align: middle; }
    tr:hover { background: rgba(30, 41, 59, 0.4); }
    .table-container { overflow-x: auto; border: 1px solid var(--card-border); border-radius: 8px; background: var(--card-bg); }
    .btn { background: #1E293B; color: var(--text-main); border: 1px solid var(--card-border); padding: 5px 12px; border-radius: 6px; cursor: pointer; font-size: 0.8rem; font-weight: 600; transition: all 0.2s; }
    .btn:hover { background: #2D3C5A; }
    .btn-primary { background: linear-gradient(135deg, #0284C7, #0369A1); border-color: #38BDF8; }
    .btn-primary:hover { background: #0284C7; }
    .btn-emerald { background: rgba(16, 185, 129, 0.2); border-color: var(--emerald); color: var(--emerald); }
    .btn-emerald:hover { background: var(--emerald); color: #0B0F19; }
    .btn-rose { background: rgba(244, 63, 94, 0.2); border-color: var(--rose); color: var(--rose); }
    .btn-rose:hover { background: var(--rose); color: #FFF; }
    .action-group { display: flex; gap: 0.4rem; }
    .toolbar { display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem; gap: 1rem; flex-wrap: wrap; }
    .search-box { background: #0E1626; border: 1px solid var(--card-border); color: var(--text-main); padding: 6px 12px; border-radius: 6px; font-size: 0.85rem; width: 300px; }
    .filters { display: flex; gap: 0.5rem; }
    select { background: #0E1626; border: 1px solid var(--card-border); color: var(--text-main); padding: 6px 10px; border-radius: 6px; font-size: 0.85rem; }
    .modal { display: none; position: fixed; top: 0; left: 0; width: 100%; height: 100%; background: rgba(0,0,0,0.7); z-index: 100; align-items: center; justify-content: center; }
    .modal.active { display: flex; }
    .modal-box { background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 12px; width: 500px; max-width: 90%; padding: 1.5rem; box-shadow: 0 10px 25px rgba(0,0,0,0.5); }
    .modal-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem; font-size: 1.1rem; font-weight: 700; }
    .form-group { margin-bottom: 1rem; }
    .form-group label { display: block; font-size: 0.8rem; color: var(--text-muted); margin-bottom: 0.4rem; }
    .form-group input, .form-group textarea, .form-group select { width: 100%; background: #0B0F19; border: 1px solid var(--card-border); color: var(--text-main); padding: 8px 12px; border-radius: 6px; font-size: 0.85rem; }
    .modal-footer { display: flex; justify-content: flex-end; gap: 0.5rem; margin-top: 1.5rem; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>Yukti</h1>
      <span>GOVERNED CONTINUAL LEARNING</span>
    </div>
    <div class="nav-tabs">
      <button class="nav-tab active" onclick="showTab('overview')">Overview</button>
      <button class="nav-tab" onclick="showTab('memory')">Epistemic Memory</button>
      <button class="nav-tab" onclick="showTab('audit')">Audit Trail</button>
      <button class="nav-tab" onclick="showTab('models')">Model Registry</button>
      <button class="nav-tab" onclick="showTab('policies')">Policies</button>
    </div>
  </header>

  <main>
    <!-- TAB 1: OVERVIEW -->
    <section id="tab-overview" class="tab-content active">
      <div class="grid-4">
        <div class="card">
          <div class="card-title">Active Model Version</div>
          <div class="card-value" id="val-active-model">None</div>
          <div class="card-sub" id="sub-active-model">Base: SmolLM2-135M</div>
        </div>
        <div class="card">
          <div class="card-title">Hardware VRAM Budget</div>
          <div class="card-value"><span id="val-vram-free">0</span> <small style="font-size: 0.9rem; color: var(--text-muted);">/ 4096 MiB</small></div>
          <div class="progress-bar-wrap"><div class="progress-bar-fill" id="bar-vram" style="width: 10%;"></div></div>
          <div class="card-sub" id="sub-vram">Target: RTX 3050 Laptop GPU</div>
        </div>
        <div class="card">
          <div class="card-title">Governed Memory Tiers</div>
          <div class="card-value"><span id="val-long-term">0</span> <small style="font-size: 0.9rem; color: var(--emerald);">Long-Term</small></div>
          <div class="card-sub"><span id="val-working">0</span> in Working Memory</div>
        </div>
        <div class="card">
          <div class="card-title">Immutable Audit Trail</div>
          <div class="card-value" id="val-total-decisions">0</div>
          <div class="card-sub">Recorded Lifecycle Events</div>
        </div>
      </div>

      <div class="card" style="margin-bottom: 2rem;">
        <div class="card-title" style="margin-bottom: 1rem;">System Diagnostics & Resource Envelope</div>
        <div id="diagnostics-view" style="font-family: monospace; font-size: 0.85rem; color: var(--blue);">Loading hardware status...</div>
      </div>
    </section>

    <!-- TAB 2: EPISTEMIC MEMORY -->
    <section id="tab-memory" class="tab-content">
      <div class="toolbar">
        <div class="filters">
          <select id="filter-tier" onchange="renderItems()">
            <option value="all">All Tiers</option>
            <option value="working">Working Memory</option>
            <option value="long_term">Long-Term Memory</option>
          </select>
          <select id="filter-status" onchange="renderItems()">
            <option value="all">All Statuses</option>
            <option value="pending">Pending</option>
            <option value="approved">Approved</option>
            <option value="rejected">Rejected</option>
            <option value="needs_evidence">Needs Evidence</option>
            <option value="withdrawn">Withdrawn</option>
          </select>
        </div>
        <input type="text" class="search-box" id="search-input" placeholder="Search knowledge text or evidence..." oninput="renderItems()">
      </div>
      <div class="table-container">
        <table>
          <thead>
            <tr>
              <th style="width: 50px;">ID</th>
              <th>Claim & Provenance</th>
              <th style="width: 100px;">Trust</th>
              <th style="width: 120px;">Tier / Status</th>
              <th>Triage Flags</th>
              <th style="width: 180px;">Actions</th>
            </tr>
          </thead>
          <tbody id="items-tbody"></tbody>
        </table>
      </div>
    </section>

    <!-- TAB 3: AUDIT TRAIL -->
    <section id="tab-audit" class="tab-content">
      <div class="card-title" style="margin-bottom: 1rem;">Append-Only Decision Manifest</div>
      <div class="table-container">
        <table>
          <thead>
            <tr>
              <th style="width: 60px;">Event</th>
              <th style="width: 160px;">Action</th>
              <th style="width: 90px;">Item ID</th>
              <th style="width: 120px;">Actor</th>
              <th>Audit Note & Rationale</th>
              <th style="width: 180px;">Timestamp (UTC)</th>
            </tr>
          </thead>
          <tbody id="decisions-tbody"></tbody>
        </table>
      </div>
    </section>

    <!-- TAB 4: MODEL REGISTRY -->
    <section id="tab-models" class="tab-content">
      <div class="card-title" style="margin-bottom: 1rem;">Candidate Continual Learning Versions & Benchmark Gates</div>
      <div class="table-container">
        <table>
          <thead>
            <tr>
              <th>Version ID</th>
              <th>Base Model</th>
              <th>Novel PPL</th>
              <th>Control PPL</th>
              <th>Benchmark Gate</th>
              <th>Status</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody id="models-tbody"></tbody>
        </table>
      </div>
    </section>

    <!-- TAB 5: POLICIES -->
    <section id="tab-policies" class="tab-content">
      <div class="card-title" style="margin-bottom: 1rem;">Active Governance Policy Catalog</div>
      <div class="grid-4" id="policies-grid"></div>
    </section>
  </main>

  <!-- REVIEW MODAL -->
  <div class="modal" id="review-modal">
    <div class="modal-box">
      <div class="modal-header">
        <span>Review Knowledge Candidate</span>
        <button class="btn" onclick="closeModal('review-modal')">&times;</button>
      </div>
      <div class="form-group">
        <label>Candidate ID</label>
        <input type="text" id="modal-review-id" readonly>
      </div>
      <div class="form-group">
        <label>Decision</label>
        <select id="modal-review-decision">
          <option value="approve">Approve (Eligible for Promotion)</option>
          <option value="reject">Reject</option>
          <option value="defer">Defer</option>
          <option value="request_evidence">Request Additional Evidence</option>
        </select>
      </div>
      <div class="form-group">
        <label>Reviewer Name</label>
        <input type="text" id="modal-review-by" value="researcher">
      </div>
      <div class="form-group">
        <label>Review Rationale / Notes</label>
        <textarea id="modal-review-note" rows="3" placeholder="Provide verifiable justification for this review decision..."></textarea>
      </div>
      <div class="modal-footer">
        <button class="btn" onclick="closeModal('review-modal')">Cancel</button>
        <button class="btn btn-primary" onclick="submitReview()">Save Decision</button>
      </div>
    </div>
  </div>

  <script>
    let appData = null;

    function showTab(tabId) {
      document.querySelectorAll('.nav-tab').forEach(t => t.classList.remove('active'));
      document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
      const activeBtn = Array.from(document.querySelectorAll('.nav-tab')).find(b => b.getAttribute('onclick').includes(tabId));
      if (activeBtn) activeBtn.classList.add('active');
      const content = document.getElementById('tab-' + tabId);
      if (content) content.classList.add('active');
    }

    async function loadData() {
      try {
        const resp = await fetch('/api/data');
        appData = await resp.json();
        renderOverview();
        renderItems();
        renderDecisions();
        renderModels();
        renderPolicies();
      } catch (e) {
        console.error('Failed to load dashboard data:', e);
      }
    }

    function renderOverview() {
      const activeModel = appData.models.active;
      document.getElementById('val-active-model').innerText = activeModel ? activeModel.version_id : 'Base Model';
      document.getElementById('sub-active-model').innerText = activeModel ? `Status: Active (${activeModel.base_model})` : 'Unadapted SmolLM2-135M';
      
      const hw = appData.hardware;
      if (hw) {
        document.getElementById('val-vram-free').innerText = Math.round(hw.gpu_vram_free_mb || 0);
        const pct = Math.min(100, Math.round(((hw.gpu_vram_total_mb - hw.gpu_vram_free_mb) / (hw.gpu_vram_total_mb || 1)) * 100));
        document.getElementById('bar-vram').style.width = Math.max(5, pct) + '%';
        document.getElementById('sub-vram').innerText = `${hw.device_name} (Backend: ${hw.execution_backend})`;
        document.getElementById('diagnostics-view').innerHTML = `<pre>${JSON.stringify(hw, null, 2)}</pre>`;
      }

      const stats = appData.stats;
      document.getElementById('val-long-term').innerText = stats.tier_distribution.long_term || 0;
      document.getElementById('val-working').innerText = stats.tier_distribution.working || 0;
      document.getElementById('val-total-decisions').innerText = stats.total_decisions_logged || 0;
    }

    function renderItems() {
      const tbody = document.getElementById('items-tbody');
      tbody.innerHTML = '';
      const tierFilter = document.getElementById('filter-tier').value;
      const statusFilter = document.getElementById('filter-status').value;
      const search = document.getElementById('search-input').value.toLowerCase();

      const items = (appData.items || []).filter(item => {
        if (tierFilter !== 'all' && item.tier !== tierFilter) return false;
        if (statusFilter !== 'all' && item.status !== statusFilter) return false;
        if (search) {
          const matchText = (item.text || '').toLowerCase().includes(search);
          const matchEvidence = (item.evidence || '').toLowerCase().includes(search);
          const matchSource = (item.source || '').toLowerCase().includes(search);
          if (!matchText && !matchEvidence && !matchSource) return false;
        }
        return true;
      });

      if (items.length === 0) {
        tbody.innerHTML = '<tr><td colspan="6" style="text-align:center; color: var(--text-muted); padding: 2rem;">No knowledge items found matching current filters.</td></tr>';
        return;
      }

      items.forEach(item => {
        const tr = document.createElement('tr');
        const trustPct = Math.round((item.trust || 0) * 100);
        const statusBadge = item.status === 'approved' ? 'badge-emerald' : item.status === 'rejected' ? 'badge-rose' : item.status === 'pending' ? 'badge-amber' : 'badge-blue';
        const tierBadge = item.tier === 'long_term' ? 'badge-emerald' : 'badge-blue';

        let flagsHtml = '';
        if (item.flags && item.flags.length > 0) {
          item.flags.forEach(f => {
            const bClass = f.severity === 'blocker' ? 'badge-rose' : 'badge-amber';
            flagsHtml += `<span class="badge ${bClass}" title="${f.message}" style="margin-right: 4px; margin-bottom: 2px;">${f.code}</span>`;
          });
        } else {
          flagsHtml = '<span style="color: var(--emerald); font-size: 0.75rem;">✓ Clean</span>';
        }

        let actions = `<div class="action-group">`;
        if (item.status === 'pending') {
          actions += `<button class="btn btn-emerald" onclick="openReviewModal(${item.id})">Review</button>`;
        } else if (item.status === 'approved' && item.tier === 'working') {
          actions += `<button class="btn btn-primary" onclick="promoteItem(${item.id})">Promote</button>`;
        }
        if (item.status !== 'withdrawn') {
          actions += `<button class="btn btn-rose" onclick="withdrawItem(${item.id})">Withdraw</button>`;
        }
        actions += `</div>`;

        tr.innerHTML = `
          <td><strong>#${item.id}</strong></td>
          <td>
            <div style="font-weight: 600; margin-bottom: 4px;">${escapeHtml(item.text)}</div>
            <div style="font-size: 0.75rem; color: var(--text-muted);">
              <strong>Source:</strong> <a href="${escapeHtml(item.source)}" target="_blank" style="color: var(--blue); text-decoration: none;">${escapeHtml(item.source || 'None')}</a> |
              <strong>Evidence:</strong> <em>"${escapeHtml(item.evidence || 'None')}"</em>
            </div>
          </td>
          <td><span class="badge ${trustPct >= 90 ? 'badge-emerald' : trustPct >= 70 ? 'badge-blue' : 'badge-amber'}">${trustPct}%</span></td>
          <td>
            <span class="badge ${tierBadge}" style="margin-bottom: 2px; display:inline-block;">${item.tier}</span><br>
            <span class="badge ${statusBadge}">${item.status}</span>
          </td>
          <td>${flagsHtml}</td>
          <td>${actions}</td>
        `;
        tbody.appendChild(tr);
      });
    }

    function renderDecisions() {
      const tbody = document.getElementById('decisions-tbody');
      tbody.innerHTML = '';
      (appData.decisions || []).forEach(d => {
        const tr = document.createElement('tr');
        const badgeClass = d.action.includes('promoted') ? 'badge-emerald' : d.action.includes('rollback') ? 'badge-amber' : d.action.includes('withdrawn') ? 'badge-rose' : 'badge-blue';
        tr.innerHTML = `
          <td>#${d.id}</td>
          <td><span class="badge ${badgeClass}">${d.action}</span></td>
          <td>${d.knowledge_id ? '#' + d.knowledge_id : '—'}</td>
          <td><strong style="color: var(--text-main);">${escapeHtml(d.actor)}</strong></td>
          <td style="color: var(--text-muted);">${escapeHtml(d.note)}</td>
          <td style="font-size: 0.75rem; color: var(--text-muted);">${d.created_at}</td>
        `;
        tbody.appendChild(tr);
      });
    }

    function renderModels() {
      const tbody = document.getElementById('models-tbody');
      tbody.innerHTML = '';
      const versions = appData.models.versions || [];
      const activeId = appData.models.active ? appData.models.active.version_id : null;

      if (versions.length === 0) {
        tbody.innerHTML = '<tr><td colspan="7" style="text-align:center; color: var(--text-muted); padding: 2rem;">No model versions registered yet. Run adaptation through CLI or script.</td></tr>';
        return;
      }

      versions.forEach(v => {
        const tr = document.createElement('tr');
        const isActive = v.version_id === activeId;
        const gateBadge = v.gate_passed ? '<span class="badge badge-emerald">PASSED</span>' : '<span class="badge badge-rose">REJECTED</span>';
        let actionBtn = '';
        if (v.gate_passed && !isActive) {
          actionBtn = `<button class="btn btn-emerald" onclick="promoteModel('${v.version_id}')">Promote to Active</button>`;
        } else if (isActive) {
          actionBtn = `<button class="btn btn-rose" onclick="rollbackModel()">Rollback Active</button>`;
        }
        tr.innerHTML = `
          <td><strong>${v.version_id}</strong> ${isActive ? '<span class="badge badge-emerald" style="margin-left: 6px;">ACTIVE</span>' : ''}</td>
          <td style="font-size: 0.75rem; color: var(--text-muted);">${v.base_model}</td>
          <td><span style="color: var(--cyan); font-weight: 600;">${v.metrics ? v.metrics.novel_perplexity : '—'}</span></td>
          <td><span style="color: var(--emerald); font-weight: 600;">${v.metrics ? v.metrics.control_perplexity : '—'}</span></td>
          <td>${gateBadge}</td>
          <td><span class="badge ${v.status === 'active' ? 'badge-emerald' : 'badge-blue'}">${v.status}</span></td>
          <td>${actionBtn}</td>
        `;
        tbody.appendChild(tr);
      });
    }

    function renderPolicies() {
      const grid = document.getElementById('policies-grid');
      grid.innerHTML = '';
      (appData.policies || []).forEach(p => {
        const card = document.createElement('div');
        card.className = 'card';
        card.innerHTML = `
          <div class="card-title">${p.policy_id}</div>
          <div style="font-size: 0.85rem; margin-bottom: 0.75rem;"><strong>Min Trust:</strong> <span class="badge badge-emerald">${Math.round(p.minimum_trust * 100)}%</span></div>
          <div style="font-size: 0.8rem; color: var(--text-muted); margin-bottom: 0.4rem;">• Require Source: <strong>${p.require_source}</strong></div>
          <div style="font-size: 0.8rem; color: var(--text-muted); margin-bottom: 0.4rem;">• Require Evidence: <strong>${p.require_evidence}</strong></div>
          <div style="font-size: 0.8rem; color: var(--text-muted); margin-bottom: 0.4rem;">• Allow Training: <strong>${p.allow_training}</strong></div>
          <div style="font-size: 0.8rem; color: var(--text-muted);">• Block Sensitive: <strong>${p.block_sensitive_content}</strong></div>
        `;
        grid.appendChild(card);
      });
    }

    function openReviewModal(id) {
      document.getElementById('modal-review-id').value = id;
      document.getElementById('modal-review-note').value = '';
      document.getElementById('review-modal').classList.add('active');
    }
    function closeModal(modalId) {
      document.getElementById(modalId).classList.remove('active');
    }

    async function submitReview() {
      const id = parseInt(document.getElementById('modal-review-id').value);
      const decision = document.getElementById('modal-review-decision').value;
      const by = document.getElementById('modal-review-by').value;
      const note = document.getElementById('modal-review-note').value;
      await fetch('/api/review', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({id, decision, by, note})
      });
      closeModal('review-modal');
      await loadData();
    }

    async function promoteItem(id) {
      if (!confirm(`Promote approved item #${id} to long-term memory?`)) return;
      await fetch('/api/promote', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({id, by: 'researcher'})
      });
      await loadData();
    }

    async function withdrawItem(id) {
      const reason = prompt('Please enter a mandatory rationale for withdrawing this item:');
      if (!reason) return;
      await fetch('/api/withdraw', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({id, by: 'researcher', reason})
      });
      await loadData();
    }

    async function promoteModel(version_id) {
      if (!confirm(`Promote model version '${version_id}' to ACTIVE?`)) return;
      await fetch('/api/model/promote', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({version_id, by: 'researcher'})
      });
      await loadData();
    }

    async function rollbackModel() {
      if (!confirm('Execute atomic rollback to the prior active model version?')) return;
      await fetch('/api/model/rollback', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({by: 'researcher'})
      });
      await loadData();
    }

    function escapeHtml(str) {
      if (!str) return '';
      return String(str).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
    }

    loadData();
    setInterval(loadData, 5000);
  </script>
</body>
</html>
"""


def create_handler(db_path: str, registry_path: str, policy_file: str):
    class DashboardHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/" or parsed.path == "/index.html":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(DASHBOARD_HTML.encode("utf-8"))
            elif parsed.path == "/api/data":
                with Store(db_path) as store:
                    registry = ModelRegistry(registry_path)
                    policies = load_policies(policy_file)
                    stats = store.stats()
                    hardware = check_resource_envelope()
                    items = store.list_items()
                    decisions = store.decisions()
                    models = {
                        "active": registry.get_active_version(),
                        "versions": registry.list_versions(),
                    }
                    pol_list = [p.__dict__ for p in policies.values()]
                data = {
                    "stats": stats,
                    "hardware": hardware,
                    "items": items,
                    "decisions": decisions,
                    "models": models,
                    "policies": pol_list,
                }
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8"))
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            parsed = urllib.parse.urlparse(self.path)
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length).decode("utf-8")
            payload = json.loads(body) if body else {}

            with Store(db_path) as store:
                registry = ModelRegistry(registry_path)

                if parsed.path == "/api/review":
                    item_id = payload["id"]
                    decision = payload["decision"]
                    by = payload.get("by", "researcher")
                    note = payload.get("note", "")
                    status_map = {
                        "approve": "approved",
                        "reject": "rejected",
                        "defer": "deferred",
                        "request_evidence": "needs_evidence",
                    }
                    store.review(item_id, status_map[decision], by, note)
                    self._send_json({"status": "success", "id": item_id, "decision": decision})

                elif parsed.path == "/api/promote":
                    item_id = payload["id"]
                    by = payload.get("by", "researcher")
                    store.promote(item_id, by)
                    self._send_json({"status": "success", "id": item_id, "action": "promoted"})

                elif parsed.path == "/api/withdraw":
                    item_id = payload["id"]
                    by = payload.get("by", "researcher")
                    reason = payload["reason"]
                    store.withdraw(item_id, by, reason)
                    self._send_json({"status": "success", "id": item_id, "action": "withdrawn"})

                elif parsed.path == "/api/model/promote":
                    version_id = payload["version_id"]
                    by = payload.get("by", "researcher")
                    res = registry.promote_version(version_id, actor=by, store=store)
                    self._send_json({"status": "success", "promoted": res})

                elif parsed.path == "/api/model/rollback":
                    to_id = payload.get("to")
                    by = payload.get("by", "researcher")
                    res = registry.rollback(to_version_id=to_id, actor=by, store=store)
                    self._send_json({"status": "success", "rollback": res})
                else:
                    self.send_response(404)
                    self.end_headers()

        def _send_json(self, data: dict[str, Any]):
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))

        def log_message(self, format, *args):
            pass  # Quiet logging

    return DashboardHandler


def start_dashboard(
    db_path: str = "data/yukti.sqlite3",
    registry_path: str = "models/registry.json",
    policy_file: str = "config/policies.json",
    port: int = 8000,
    open_browser: bool = True,
) -> None:
    """Starts the local Yukti visualization server."""
    handler = create_handler(db_path, registry_path, policy_file)
    with socketserver.TCPServer(("", port), handler) as httpd:
        url = f"http://localhost:{port}"
        print(f"Yukti Visualization Dashboard active at {url}")
        print("Press Ctrl+C to stop the dashboard server.")
        if open_browser:
            threading.Timer(0.5, lambda: webbrowser.open(url)).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nDashboard stopped.")
