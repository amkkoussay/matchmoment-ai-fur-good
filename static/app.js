let dashboardData = null;
let latestPlan = null;
let csrfToken = "";
let lastScoredRecords = [];
const $ = (id) => document.getElementById(id);
const money = (n) => new Intl.NumberFormat('en-US', {style:'currency', currency:'USD', maximumFractionDigits:0}).format(Number(n || 0));
const moneyExact = (n) => new Intl.NumberFormat('en-US', {style:'currency', currency:'USD', minimumFractionDigits:2, maximumFractionDigits:2}).format(Number(n || 0));
const pct = (n) => `${Math.round(Number(n || 0) * 100)}%`;

async function api(url, options={}) {
  const requestOptions = {...options, headers:{...(options.headers || {})}};
  if (requestOptions.method && requestOptions.method.toUpperCase() !== 'GET' && csrfToken) {
    requestOptions.headers['X-CSRF-Token'] = csrfToken;
  }
  const response = await fetch(url, requestOptions);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || data.message || `Request failed (${response.status}).`);
  return data;
}
async function initializeDemoSession() {
  const response = await fetch('/api/demo/session');
  const data = await response.json().catch(() => ({}));
  if (!response.ok || !data.csrf_token) throw new Error('Could not start a secure demo session. Refresh the page.');
  csrfToken = data.csrf_token;
}
function toast(message) {
  const el = $('toast'); el.textContent = message; el.classList.add('show');
  clearTimeout(toast.timer); toast.timer = setTimeout(() => el.classList.remove('show'), 2600);
}
function showView(view) {
  document.querySelectorAll('.view').forEach(el => el.classList.toggle('active', el.id === `view-${view}`));
  document.querySelectorAll('.nav-item[data-view]').forEach(el => el.classList.toggle('active', el.dataset.view === view));
  const names = {overview:'Overview', shelters:'Shelters & needs', animals:'Adoption risk', community:'Engagement & funding', costs:'Cost estimate', allocation:'Allocation plan'};
  $('crumbTitle').textContent = names[view] || 'Overview';
  window.scrollTo({top:0, behavior:'smooth'});
}
function riskClass(score) { return score >= .65 ? 'high' : score >= .4 ? 'medium' : 'low'; }
function riskLabel(score) { return score >= .65 ? 'High' : score >= .4 ? 'Watch' : 'Low'; }
function renderPriority(shelters) {
  const top = [...shelters].sort((a,b)=>b.priority_score-a.priority_score).slice(0,4);
  $('priorityList').innerHTML = top.map(s => `
    <div class="priority-item">
      <div class="priority-main"><div class="shelter-avatar">♧</div><div><div class="priority-name">${esc(s.name)}</div><div class="priority-sub">${Number(s.food_days).toFixed(0)} food days · ${s.high_risk_count} high-risk animals</div></div></div>
      <div class="priority-score">${Math.round(s.priority_score*100)}%</div>
      <div class="priority-bar"><span style="width:${Math.round(s.priority_score*100)}%"></span></div>
    </div>`).join('') || '<div class="empty-plan">No shelter records yet.</div>';
}
function renderShelters(shelters) {
  $('shelterCards').innerHTML = shelters.map(s => `
    <article class="shelter-card">
      <div class="shelter-card-head"><div class="shelter-title"><div class="shelter-avatar">♧</div><div><h3>${esc(s.name)}</h3><div class="city">${esc(s.city || 'Location not set')} · illustrative profile</div></div></div><span class="source-pill">DEMO DATA</span></div>
      <div class="shelter-kpis">
        <div class="shelter-kpi"><span>Food remaining</span><b class="${s.food_days<=7?'warning':''}">${Number(s.food_days).toFixed(0)} days</b></div>
        <div class="shelter-kpi"><span>Medical supplies</span><b class="${s.medical_days<=7?'warning':''}">${Number(s.medical_days).toFixed(0)} days</b></div>
        <div class="shelter-kpi"><span>Funding gap</span><b>${money(s.funding_gap)}</b></div>
      </div>
      <div class="shelter-foot"><span>${s.animal_count} animals · ${s.high_risk_count} high-risk</span><b>Priority ${Math.round(s.priority_score*100)}%</b></div>
    </article>`).join('');
}
function renderAnimals(animals) {
  $('animalTableCount').textContent = `${animals.length} records`;
  $('animalTable').innerHTML = animals.map(a => `
    <tr><td class="animal-cell"><b>${esc(a.name)}</b><small>${esc(a.animal_id)}</small></td><td>${esc(a.shelter_name)}</td><td>${esc(a.species)}</td><td><span class="risk-pill ${riskClass(a.risk_100d)}">${pct(a.risk_100d)} · ${riskLabel(a.risk_100d)}</span></td><td><span class="source-pill">${a.source==='real_model'?'MODEL OUTPUT':a.source==='model_import'?'ADMIN IMPORT':'DEMO'}</span></td></tr>`).join('') || '<tr><td colspan="5">No animals imported yet.</td></tr>';
}
function renderSummary(summary) {
  $('animalCount').textContent = summary.animal_count.toLocaleString('en-US');
  $('urgentCount').textContent = summary.high_risk_count.toLocaleString('en-US');
  $('shelterCount').textContent = summary.shelter_count.toLocaleString('en-US');
  $('criticalShelters').innerHTML = `<span class="tiny-dot ${summary.critical_shelters?'green':''}"></span> ${summary.critical_shelters} with ≤7 days of food or medical supplies`;
}
function renderPlan(plan, target='allocationResult') {
  latestPlan = plan;
  const html = `<div class="allocation-results"><div class="simulation-banner inline-banner"><b>Plan preview</b><span>This is a planning simulation. No funds move.</span></div>
    <div class="allocation-summary"><div><span>Budget available</span><b>${money(plan.budget)}</b></div><div><span>Allocated</span><b>${money(plan.allocated)}</b></div><div><span>Unused pool</span><b>${money(plan.unallocated)}</b></div></div>
    ${plan.items.map(s=>`<div class="allocation-row"><div><b>${esc(s.name)}</b><small>Priority ${Math.round(s.priority_score*100)}% · cap ${money(s.allocation_cap)}</small></div><div class="allocation-track"><span style="width:${plan.allocated?Math.max(0,s.allocation/plan.allocated*100):0}%"></span></div><div class="allocation-amount">${money(s.allocation)}</div></div>`).join('')}
    <div class="remaining-note">${plan.unallocated > 0 ? `${money(plan.unallocated)} remains unallocated because shelter funding gaps or match caps were reached.` : 'The full sponsor pool was allocated without exceeding any shelter cap.'}</div>
  </div>`;
  $(target).innerHTML = html;
  if (target === 'allocationResult') $('fullAllocation').innerHTML = html;
  else $('allocationResult').innerHTML = html;
}
async function loadModelStatus() {
  let status;
  try {
    status = await api('/api/model/status');
  } catch (err) {
    // A broken or incompatible model must not prevent the rest of the dashboard from loading.
    status = {available:false, message:err.message || 'The model artifact could not be loaded.'};
  }
  const title = $('modelConnectionTitle');
  const text = $('modelConnectionText');
  const meta = $('modelConnectionMeta');
  const pill = $('modelPill');
  if (!status.available) {
    title.textContent = 'Adoption model unavailable';
    text.textContent = status.message || 'The model artifact could not be loaded.';
    meta.textContent = 'Expected artifact: models/adoption_model.joblib';
    pill.textContent = 'MODEL UNAVAILABLE';
    $('evidenceTag').textContent = 'UNAVAILABLE';
    $('evidenceAuc').textContent = '—';
    $('evidenceFoot').textContent = 'Install the pinned requirements and check the model artifact.';
    $('heroAuc').textContent = '—';
    $('heroRows').textContent = '—';
    $('heroTop10').textContent = '—';
    $('heroAucNote').textContent = 'Model unavailable';
    return;
  }
  const metrics = status.validation || {};
  const env = status.environment || {};
  title.textContent = `${String(status.model_name || 'Adoption').toUpperCase()} model connected`;
  text.textContent = `Trained on ${Number(status.training_rows || 0).toLocaleString('en-US')} historical PetFinder records from an earlier adoption dataset. Target: ${status.target || 'not adopted within 100 days'}.`;
  meta.textContent = `Data: ${status.data_source || 'historical PetFinder Adoption Prediction'} · scikit-learn ${env.scikit_learn || 'version not recorded'} · ${status.feature_count || 0} features · ${status.validation_protocol || 'validation details unavailable'}`;
  pill.textContent = 'MODEL CONNECTED';
  $('evidenceTag').textContent = 'INSTALLED';
  $('heroAucNote').textContent = 'Historical holdout · not shelter validation';
  if (Number.isFinite(Number(metrics.roc_auc))) {
    const auc = Number(metrics.roc_auc).toFixed(3);
    $('evidenceAuc').textContent = auc;
    $('heroAuc').textContent = auc;
  }
  if (status.training_rows) {
    const rows = Number(status.training_rows).toLocaleString('en-US');
    $('heroRows').textContent = rows;
    const top = Number(metrics.top10_urgent_rate || 0) * 100;
    const base = Number(metrics.base_rate || 0) * 100;
    $('evidenceFoot').textContent = `${rows} historical rows · top-risk decile: ${top.toFixed(1)}% urgent (base ${base.toFixed(1)}%); internal validation only.`;
  }
  if (Number.isFinite(Number(metrics.top10_urgent_rate))) {
    $('heroTop10').textContent = `${(Number(metrics.top10_urgent_rate) * 100).toFixed(1)}%`;
  }
}
async function loadDashboard() {
  dashboardData = await api('/api/dashboard');
  renderSummary(dashboardData.summary); renderPriority(dashboardData.shelters);
  renderShelters(dashboardData.shelters); renderAnimals(dashboardData.animals);
  await Promise.all([loadModelStatus(), loadCommunity()]);
}
async function runAllocation() {
  const budget = Number($('budgetInput').value);
  try {
    const plan = await api('/api/allocate', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({budget})});
    renderPlan(plan); toast('Allocation preview built. No funds move.');
  } catch (err) { toast(err.message); }
}
function esc(value) { return String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }

function renderCommunity(data) {
  const settings = data.settings || {};
  const totals = data.totals || {};
  window.matchRate = Number(settings.dollars_per_point || 0);
  window.communitySettings = {remaining_budget:Number(settings.remaining_budget || 0)};
  $('campaignBudget').textContent = money(settings.campaign_budget);
  $('matchedTotal').textContent = moneyExact(totals.matched_amount);
  $('remainingPool').textContent = moneyExact(settings.remaining_budget);
  $('engagementCount').textContent = Number(totals.event_count || 0).toLocaleString('en-US');
  $('participantCount').textContent = `${Number(totals.participant_count || 0).toLocaleString('en-US')} anonymous sessions · ${Number(totals.points || 0).toLocaleString('en-US')} points`;
  $('campaignBudgetInput').textContent = money(settings.campaign_budget);
  $('dollarsPerPointInput').textContent = `$${Number(settings.dollars_per_point || 0).toFixed(2)} / point`;
  const shelters = (data.shelters || []).filter(s => Number(s.event_count) > 0);
  $('communityShelters').innerHTML = shelters.map(s => `<div class="community-shelter-row"><div><b>${esc(s.name)}</b><small>${Number(s.event_count)} actions · ${Number(s.points)} points</small></div><strong>${moneyExact(s.matched_amount)}</strong></div>`).join('') || '<div class="empty-inline">Accepted community actions will appear here.</div>';
  $('campaignAnimals').innerHTML = (data.animals || []).map(a => `<article class="campaign-animal"><div class="campaign-animal-top"><span class="risk-pill ${riskClass(Number(a.risk_100d))}">${pct(a.risk_100d)} risk</span><span class="source-pill">${Number(a.event_count)} actions</span></div><h3>${esc(a.name || 'Unnamed')}</h3><p>${esc(a.species)} · ${esc(a.shelter_name)}</p><div class="campaign-match">${moneyExact(a.matched_amount)} <small>simulated match</small></div><div class="campaign-actions"><button data-engage="support" data-animal="${esc(a.animal_id)}">Support</button><button data-engage="save" data-animal="${esc(a.animal_id)}">Save</button><button data-engage="share" data-animal="${esc(a.animal_id)}" data-name="${esc(a.name || 'Animal')}">Share</button></div></article>`).join('') || '<div class="empty-inline">Score or import animals to start a campaign.</div>';
  document.querySelectorAll('[data-engage]').forEach(button => button.addEventListener('click', () => recordEngagement(button)));
  if (window.sharedAnimalToFocus) {
    const card = [...document.querySelectorAll('.campaign-animal')].find(item => item.querySelector('[data-animal]')?.dataset.animal === window.sharedAnimalToFocus);
    if (card) { showView('community'); card.classList.add('shared-highlight'); card.scrollIntoView({behavior:'smooth',block:'center'}); }
    window.sharedAnimalToFocus = null;
  }
  updateCostEstimate();
}

async function loadCommunity() {
  const data = await api('/api/community/dashboard');
  renderCommunity(data);
}

function makeId() {
  return globalThis.crypto?.randomUUID ? crypto.randomUUID() : `${Date.now()}_${Math.random().toString(36).slice(2)}_${Math.random().toString(36).slice(2)}`;
}
async function recordEngagement(button) {
  const action = button.dataset.engage;
  const animalId = button.dataset.animal;
  if (action === 'share') {
    const shareText = `Meet ${button.dataset.name}, an animal looking for support on MatchMoment.`;
    const shareUrl = new URL(`/?animal=${encodeURIComponent(animalId)}`, window.location.href).toString();
    try {
      if (navigator.share) await navigator.share({title:'Support an animal', text:shareText, url:shareUrl});
      else if (navigator.clipboard?.writeText) await navigator.clipboard.writeText(`${shareText} ${shareUrl}`);
      else throw new Error('Sharing is unavailable in this browser.');
    } catch (err) {
      if (err.name === 'AbortError') return;
      toast(err.message || 'Could not share this animal.'); return;
    }
  }
  button.disabled = true;
  try {
    const result = await api('/api/engagements', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({
      animal_id:animalId, action, request_id:makeId()
    })});
    toast(`${action[0].toUpperCase()+action.slice(1)} recorded · ${moneyExact(result.matched_amount)} simulated match`);
    await loadCommunity();
  } catch (err) { toast(err.message); button.disabled = false; }
}

const costInputIds = ['costHosting','costMonthlyUsers','costInferenceRuns','costInferenceFee','costEngagementRate','costActions','costPoints'];
function updateCostEstimate() {
  if (!$('costHosting')) return;
  const values = Object.fromEntries(costInputIds.map(id => [id, Number($(id).value)]));
  if (Object.values(values).some(v => !Number.isFinite(v) || v < 0) || values.costMonthlyUsers <= 0) {
    ['costHostingResult','costInferenceResult','costTotalResult','costFundingResult','costDifferenceResult'].forEach(id => $(id).textContent='—');
    return;
  }
  const scale = 1000 / values.costMonthlyUsers;
  const host = values.costHosting * scale;
  const inference = values.costInferenceRuns / 1000 * values.costInferenceFee;
  const total = host + inference;
  const engaged = 1000 * Math.min(values.costEngagementRate, 100) / 100;
  const grossMatch = engaged * values.costActions * values.costPoints * Number(window.matchRate || 0);
  const pool = Number(window.communitySettings?.remaining_budget ?? Infinity);
  const simulatedFunding = Math.min(grossMatch, pool);
  const difference = simulatedFunding - total;
  $('costHostingResult').textContent=moneyExact(host);
  $('costInferenceResult').textContent=moneyExact(inference);
  $('costTotalResult').textContent=moneyExact(total);
  $('costFundingResult').textContent=moneyExact(simulatedFunding);
  $('costDifferenceResult').textContent=moneyExact(difference);
  $('costDifferenceResult').classList.toggle('negative', difference < 0);
  $('costDifferenceResult').classList.toggle('positive', difference >= 0);
  $('costFormula').textContent=`Scenario: ${engaged.toFixed(0)} engaged users × ${values.costActions} actions × ${values.costPoints} points × ${moneyExact(window.matchRate || 0)}/point. Match estimate is capped by the remaining demo pool; it is not real revenue.`;
}

// Navigation
 document.querySelectorAll('[data-view]').forEach(btn=>btn.addEventListener('click',()=>showView(btn.dataset.view)));
 document.querySelectorAll('[data-open]').forEach(btn=>btn.addEventListener('click',()=>showView(btn.dataset.open)));
 $('runPlan').addEventListener('click',runAllocation); $('runTop').addEventListener('click',()=>{showView('overview');runAllocation();});
 costInputIds.forEach(id=>$(id).addEventListener('input',updateCostEstimate));
 window.sharedAnimalToFocus = new URLSearchParams(window.location.search).get('animal');
 async function scoreRawCsv(file){
   if(!file) return;
   $('rawImportMessage').textContent='Running the trained adoption model…';
   $('rawImportMessage').classList.remove('error');
   const form=new FormData();form.append('file',file);
   try {
     const result=await api('/api/animals/score',{method:'POST',body:form});
     const average = Number(result.average_risk || 0) * 100;
     const details = `Average risk ${average.toFixed(1)}% · ${result.high_risk_count || 0} high · ${result.watch_count || 0} watch · ${result.low_risk_count || 0} low.`;
     lastScoredRecords = result.records || [];
     $('downloadScoredCsv').hidden = !lastScoredRecords.length;
     $('rawImportMessage').textContent=`${result.message} ${details}`;
     await loadDashboard();
     toast(result.message);
   } catch(err) {
     $('rawImportMessage').textContent=err.message;
     $('rawImportMessage').classList.add('error');
   }
   $('rawCsvInput').value='';
 }
 $('rawCsvInput').addEventListener('change',e=>scoreRawCsv(e.target.files[0]));
 const rawDrop=$('rawDropzone');
 ['dragenter','dragover'].forEach(evt=>rawDrop.addEventListener(evt,e=>{e.preventDefault();rawDrop.classList.add('dragover');}));
 ['dragleave','drop'].forEach(evt=>rawDrop.addEventListener(evt,e=>{e.preventDefault();rawDrop.classList.remove('dragover');}));
 rawDrop.addEventListener('drop',e=>scoreRawCsv(e.dataTransfer.files[0]));
$('downloadScoredCsv').addEventListener('click', () => {
  if (!lastScoredRecords.length) return;
  const columns = ['animal_id','shelter_name','name','species','risk_100d','source'];
  const escapeCsv = value => {
    let text = String(value ?? '');
    if (/^[=+\-@\t\r]/.test(text)) text = `'${text}`;
    return `"${text.replace(/"/g, '""')}"`;
  };
  const csv = [columns.join(','), ...lastScoredRecords.map(row => columns.map(key => escapeCsv(row[key])).join(','))].join('\n');
  const blob = new Blob([csv], {type:'text/csv;charset=utf-8;'});
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a'); link.href = url; link.download = 'matchmoment_scored_animals.csv'; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

initializeDemoSession().then(loadDashboard).catch(err=>toast(`Could not load workspace: ${err.message}`));
