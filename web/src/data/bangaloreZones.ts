export interface BangaloreZone {
  id: string;
  name: string;
  shortName: string;
  lat: number;
  lon: number;
  description: string;
}

export const BANGALORE_ZONES: BangaloreZone[] = [
  {
    id: 'central',
    name: 'Central Bangalore (MG Road / Vidhana Soudha)',
    shortName: 'Central (MG Rd)',
    lat: 12.9716,
    lon: 77.5946,
    description: 'Heart of Bangalore, Bowring & Lady Curzon, Mallya Hospital'
  },
  {
    id: 'indiranagar',
    name: 'Indiranagar / Halasuru',
    shortName: 'Indiranagar',
    lat: 12.9785,
    lon: 77.6409,
    description: 'East Zone, Chinmaya Mission Hospital, Manipal Old Airport Rd'
  },
  {
    id: 'koramangala',
    name: 'Koramangala / HSR Layout',
    shortName: 'Koramangala',
    lat: 12.9304,
    lon: 77.6186,
    description: "South-East Zone, St. John's Medical College Hospital"
  },
  {
    id: 'whitefield',
    name: 'Whitefield / ITPL / Marathahalli',
    shortName: 'Whitefield',
    lat: 12.9772,
    lon: 77.7297,
    description: 'East IT Corridor, Manipal Whitefield, Vydehi Institute'
  },
  {
    id: 'jayanagar',
    name: 'Jayanagar / JP Nagar / BTM',
    shortName: 'Jayanagar',
    lat: 12.9234,
    lon: 77.5982,
    description: 'South Zone, Sri Jayadeva Institute of Cardiology, Sagar Hospitals'
  },
  {
    id: 'hebbal',
    name: 'Hebbal / Sahakar Nagar',
    shortName: 'Hebbal',
    lat: 13.0365,
    lon: 77.5915,
    description: 'North Zone, Aster CMI Hospital, Baptist Hospital'
  },
  {
    id: 'electronic_city',
    name: 'Electronic City / Bommasandra',
    shortName: 'Electronic City',
    lat: 12.8452,
    lon: 77.6602,
    description: 'South Industrial Corridor, Narayana Health City, Mazumdar Shaw'
  },
  {
    id: 'yelahanka',
    name: 'Yelahanka / New Airport Rd',
    shortName: 'Yelahanka',
    lat: 13.1007,
    lon: 77.5963,
    description: 'Far North Zone, Manipal Yelahanka, Cytecare Cancer Hospital'
  }
];
