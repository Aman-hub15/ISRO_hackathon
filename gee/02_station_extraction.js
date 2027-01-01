var stations = ee.FeatureCollection([
  ee.Feature(ee.Geometry.Point([77.3160, 28.6469]), {station_id: 'DL001', city: 'Delhi'}),
  ee.Feature(ee.Geometry.Point([75.8073, 30.9010]), {station_id: 'PB001', city: 'Ludhiana'}),
  ee.Feature(ee.Geometry.Point([77.4055, 23.2352]), {station_id: 'MP001', city: 'Bhopal'})
]);

var RADIUS_M = 10000;
var footprints = stations.map(function(f) { return f.buffer(RADIUS_M); });

var start  = ee.Date('2023-10-01');
var nDays  = 3;
var AVO_CM2 = 6.02214076e19;
var SENTINEL = -9999;

var no2  = ee.ImageCollection('COPERNICUS/S5P/OFFL/L3_NO2')
             .select('tropospheric_NO2_column_number_density');
var hcho = ee.ImageCollection('COPERNICUS/S5P/OFFL/L3_HCHO')
             .select('tropospheric_HCHO_column_number_density');
var co   = ee.ImageCollection('COPERNICUS/S5P/OFFL/L3_CO')
             .select('CO_column_number_density');
var aod  = ee.ImageCollection('MODIS/061/MCD19A2_GRANULES')
             .select('Optical_Depth_055');

var igp = ee.Geometry.Rectangle([72.0, 21.0, 89.0, 32.0]);
var t1all = start.advance(nDays, 'day');
print('NO2 images:',  no2.filterDate(start, t1all).filterBounds(igp).size());
print('HCHO images:', hcho.filterDate(start, t1all).filterBounds(igp).size());
print('CO images:',   co.filterDate(start, t1all).filterBounds(igp).size());
print('AOD images:',  aod.filterDate(start, t1all).filterBounds(igp).size());

function safeMean(coll, t0, t1, bandName, factor) {
  var sub = coll.filterDate(t0, t1);
  var img = ee.Image(ee.Algorithms.If(
    sub.size().gt(0),
    sub.mean().multiply(factor),
    ee.Image.constant(SENTINEL)
  ));
  return img.rename(bandName).toFloat();
}

function sampleDay(dayOffset) {
  var t0 = start.advance(dayOffset, 'day');
  var t1 = t0.advance(1, 'day');

  var stack = safeMean(no2,  t0, t1, 'no2_col',  AVO_CM2)
    .addBands(safeMean(hcho, t0, t1, 'hcho_col', AVO_CM2))
    .addBands(safeMean(co,   t0, t1, 'co_col',   AVO_CM2))
    .addBands(safeMean(aod,  t0, t1, 'aod_055',  0.001));

  return stack.reduceRegions({
    collection: footprints,
    reducer: ee.Reducer.mean().combine({
      reducer2: ee.Reducer.count(), sharedInputs: true
    }),
    scale: 1113.2,
    tileScale: 4
  }).map(function(f) {
    return f.set('date', t0.format('YYYY-MM-dd')).setGeometry(null);
  });
}

var samples = ee.FeatureCollection(
  ee.List.sequence(0, nDays - 1).map(sampleDay)
).flatten();

print('Preview (first 5 rows):', samples.limit(5));

Export.table.toDrive({
  collection: samples,
  description: 'satellite_features_r' + RADIUS_M + 'm',
  folder: 'gee_exports',
  fileNamePrefix: 'satellite_features_stations_daily_r' + RADIUS_M + 'm',
  fileFormat: 'CSV',
  selectors: ['date', 'station_id', 'city',
              'no2_col_mean',  'no2_col_count',
              'hcho_col_mean', 'hcho_col_count',
              'co_col_mean',   'co_col_count',
              'aod_055_mean',  'aod_055_count']
});
