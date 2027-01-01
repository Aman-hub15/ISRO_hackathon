var india = ee.FeatureCollection('FAO/GAUL/2015/level0')
              .filter(ee.Filter.eq('ADM0_NAME', 'India'));
var roi = india.geometry();
var igp = ee.Geometry.Rectangle([72.0, 21.0, 89.0, 32.0]);

var start = ee.Date('2023-10-01');
var nMonths = 4;

var AVO_CM2 = 6.02214076e19;

var hcho = ee.ImageCollection('COPERNICUS/S5P/OFFL/L3_HCHO')
             .select('tropospheric_HCHO_column_number_density')
             .filterDate(start, start.advance(nMonths, 'month'))
             .filterBounds(roi)
             .map(function(img) {
               return img.multiply(AVO_CM2)
                         .rename('hcho')
                         .copyProperties(img, ['system:time_start']);
             });

print('Orbits found:', hcho.size());

var monthly = ee.ImageCollection.fromImages(
  ee.List.sequence(0, nMonths - 1).map(function(m) {
    var t0  = start.advance(m, 'month');
    var t1  = t0.advance(1, 'month');
    var sub = hcho.filterDate(t0, t1);
    return sub.mean().rename('hcho_mean')
              .addBands(sub.count().rename('obs_count'))
              .set('system:time_start', t0.millis())
              .set('label', t0.format('YYYY-MM'));
  })
);

var vis = {
  min: 2e15, max: 2.5e16,
  palette: ['000004', '3b0f70', '8c2981', 'de4968', 'fe9f6d', 'fcfdbf']
};
Map.centerObject(roi, 5);
Map.addLayer(ee.Image(monthly.first()).select('hcho_mean').clip(roi),
             vis, 'HCHO month 1');
Map.addLayer(ee.Image(monthly.first()).select('obs_count').clip(roi),
             {min: 0, max: 40, palette: ['white', 'black']},
             'Obs count month 1', false);

print(ui.Chart.image.series({
  imageCollection: monthly.select('hcho_mean'),
  region: igp,
  reducer: ee.Reducer.mean(),
  scale: 10000
}).setOptions({title: 'IGP mean HCHO column', vAxis: {title: 'molec cm-2'}}));

var labels = monthly.aggregate_array('label').getInfo();
for (var i = 0; i < labels.length; i++) {
  var img = ee.Image(monthly.filter(ee.Filter.eq('label', labels[i])).first());
  Export.image.toDrive({
    image: img.select(['hcho_mean', 'obs_count']).clip(roi).toFloat(),
    description: 'hcho_monthly_' + labels[i].replace('-', '_'),
    folder: 'gee_exports',
    fileNamePrefix: 'hcho_monthly_' + labels[i].replace('-', '_') + '_india',
    region: roi,
    scale: 5000,
    crs: 'EPSG:4326',
    maxPixels: 1e10,
    fileFormat: 'GeoTIFF'
  });
}
print('Started ' + labels.length + ' export tasks. Check the Tasks tab.');
