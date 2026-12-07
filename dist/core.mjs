export const CLASS_IDS = ['healthy', 'common_rust', 'northern_leaf_blight', 'grey_leaf_spot'];
export const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
export function validApiOrigin(value, currentOrigin) {
  const u = new URL(value || currentOrigin);
  if (u.username || u.password || u.search || u.hash || (u.pathname !== '/' && u.pathname !== '')) throw new Error('Use the service origin only, without a path, credentials or query.');
  if (u.protocol !== 'https:' && !(u.protocol === 'http:' && ['localhost', '127.0.0.1', '[::1]'].includes(u.hostname))) throw new Error('Use HTTPS, or a localhost address for local development.');
  return u.origin;
}
export function validatePrediction(data) {
  if (!data || data.mode !== 'model' || !['prediction','uncertain','retake'].includes(data.status)) throw new Error('The service returned an unsupported result.');
  if (typeof data.model_version !== 'string' || !data.model_version || data.model_version.length > 120) throw new Error('The service must identify its model version.');
  if (data.status === 'retake') return {status:'retake',mode:'model',model_version:data.model_version};
  const scores = data.scores;
  if (!scores || Object.keys(scores).length !== 4 || CLASS_IDS.some(k => typeof scores[k] !== 'number' || !Number.isFinite(scores[k]) || scores[k] < 0 || scores[k] > 1)) throw new Error('The model returned invalid class scores.');
  if (Math.abs(Object.values(scores).reduce((a,b)=>a+b,0) - 1) > .01) throw new Error('Model scores must sum to one.');
  const ranked = CLASS_IDS.toSorted((a,b) => scores[b]-scores[a]);
  if (data.status === 'prediction' && (data.condition !== ranked[0] || scores[ranked[0]] < .7 || scores[ranked[0]]-scores[ranked[1]] < .15)) throw new Error('The service returned a confident label with uncertain scores.');
  return {status:data.status,condition:data.status === 'prediction' ? data.condition : null,scores:Object.fromEntries(CLASS_IDS.map(k=>[k,scores[k]])),mode:'model',model_version:data.model_version};
}
export function createSavedSummary(result, now = new Date()) {
  return {id:globalThis.crypto.randomUUID(),created_at:now.toISOString(),mode:result.mode,status:result.status,condition:CLASS_IDS.includes(result.condition)?result.condition:null,model_version:result.mode==='model'?result.model_version:null,scores:result.scores||null};
}
export function validSavedItem(item) {
  if (!item || typeof item.id !== 'string' || item.id.length>80 || !Number.isFinite(Date.parse(item.created_at)) || !['demo','model'].includes(item.mode) || !['prediction','uncertain'].includes(item.status)) return false;
  if (item.status === 'prediction' && !CLASS_IDS.includes(item.condition)) return false;
  if (item.status === 'uncertain' && item.condition !== null) return false;
  if (item.mode === 'model') {try {validatePrediction(item);} catch {return false;}}
  return true;
}
