import test from 'node:test';
import assert from 'node:assert/strict';
import {CLASS_IDS, validApiOrigin, validatePrediction, createSavedSummary, validSavedItem} from '../dist/core.mjs';

const prediction={mode:'model',status:'prediction',condition:'common_rust',model_version:'test-only',scores:{healthy:.05,common_rust:.82,northern_leaf_blight:.08,grey_leaf_spot:.05}};
test('model class order and result contract match the app',()=>assert.equal(validatePrediction(prediction).condition,'common_rust'));
test('low scores cannot be presented as a confident disease label',()=>assert.throws(()=>validatePrediction({...prediction,scores:{healthy:.3,common_rust:.3,northern_leaf_blight:.2,grey_leaf_spot:.2}})));
test('malformed or fabricated scores are rejected',()=>{for(const scores of [null,{healthy:NaN}, {...prediction.scores,healthy:.7}]) assert.throws(()=>validatePrediction({...prediction,scores}));});
test('service URL cannot contain credentials or use remote cleartext',()=>{for(const url of ['http://example.com','https://user:pass@example.com','https://example.com/api','javascript:alert(1)']) assert.throws(()=>validApiOrigin(url,'https://app.example'));assert.equal(validApiOrigin('http://localhost:8000','https://app.example'),'http://localhost:8000');});
test('saved summary contains neither photo nor API URL',()=>{const summary=createSavedSummary({...prediction,file:'private.jpg',image:'pixels',api:'https://private.example'});assert.equal(summary.mode,'model');assert.equal(summary.file,undefined);assert.equal(summary.image,undefined);assert.equal(summary.api,undefined);assert.ok(!JSON.stringify(summary).includes('private'));assert.ok(validSavedItem(summary));});
test('invalid saved disease IDs and modes are discarded',()=>{assert.equal(validSavedItem({...createSavedSummary(prediction),condition:'wheat_rust'}),false);assert.equal(validSavedItem({...createSavedSummary(prediction),mode:'setup'}),false);});
test('demo summary never claims a model version',()=>{const summary=createSavedSummary({mode:'demo',status:'prediction',condition:CLASS_IDS[0]});assert.equal(summary.model_version,null);assert.ok(validSavedItem(summary));});
